"""CUDA-graph greedy decoding, dense and Indexer-sparse.

`GraphDecoder` decodes on top of the prefilled `StaticKVCache` with a single-token step
captured as a CUDA graph. In sparse mode each layer attends only to the Indexer's top-B
history tokens, the resident set and the current turn.
"""

from __future__ import annotations

import time

import torch

from .decoder import Generation
from .sparse_attention import attend_lse, gather_kv, get_backend, merge_partials
from sparsegui.utils import Timer

BUCKET_STEP = 8192


def default_buckets(capacity: int, step: int = BUCKET_STEP) -> tuple[int, ...]:
    """Every multiple of ``step`` below ``capacity``, then ``capacity`` itself."""
    return tuple(range(step, int(capacity), step)) + (int(capacity),)


class GraphDecoder:
    """Greedy decoding of the prefilled prompt with a captured single-token step (dense,
    or sparse when an Indexer and resident spec are given)."""

    def __init__(self, decoder, *, backend: str = "flash", indexer=None, resident=None,
                 budget: int = 2048, buckets=None, score_dtype: torch.dtype = torch.bfloat16,
                 max_new_tokens: int | None = None):
        from .kv_cache import StaticKVCache
        from .sparse_attention import IndexerScorer

        self.decoder = decoder
        self.model = decoder.model
        self.cache = decoder.cache
        if not isinstance(self.cache, StaticKVCache):
            raise TypeError("GraphDecoder needs the decoder to run on a StaticKVCache")
        self._init_common(backend, buckets, max_new_tokens, self.cache.layers[0].kbuf.device)
        self.indexer, self.resident = indexer, resident
        if score_dtype not in (torch.float32, torch.bfloat16):
            raise ValueError("score_dtype must be float32 or bfloat16")
        self.budget, self.score_dtype = int(budget), score_dtype
        self.scorer = None
        if indexer is not None:
            if resident is None or resident.tail_window < 1:
                raise ValueError("sparse decode needs a resident spec with tail_window >= 1 "
                                 "(the last prompt token's Indexer key is not projected)")
            self.scorer = IndexerScorer(indexer, self.cache)
            self.wq_t = indexer.w_q.weight.detach().float().t().contiguous().to(self.device)
            self._init_sparse_state()

    def _init_common(self, backend, buckets, max_new_tokens, device) -> None:
        self.lm = self.model.model.language_model
        self.attend = get_backend(backend)
        self.backend = backend
        self.max_new_tokens = int(max_new_tokens or self.decoder.max_new_tokens)
        self.C = self.cache.capacity
        self.buckets = tuple(sorted(buckets)) if buckets else default_buckets(self.C)
        if self.buckets[-1] > self.C:
            raise ValueError(f"bucket {self.buckets[-1]} exceeds the cache capacity {self.C}")
        a0 = self.lm.layers[0].self_attn
        self.head_dim, self.scaling = a0.head_dim, a0.scaling
        self.device = dev = device
        self.tok = torch.zeros(1, 1, dtype=torch.long, device=dev)
        self.seq_len = torch.zeros((), dtype=torch.long, device=dev)
        self.rope_delta = torch.zeros(1, dtype=torch.long, device=dev)
        self.logits = torch.zeros(self.model.lm_head.out_features, dtype=self.model.dtype,
                                  device=dev)
        self._graphs: dict = {}
        self._pool = None
        self._compact = False                  # decided per reply in _prepare

    def _init_sparse_state(self) -> None:
        """Fixed-address buffers of the sparse step."""
        dev, res = self.device, self.resident
        n_res = len(res.head_positions) + res.tail_window
        self.routed = torch.zeros(self.C, dtype=torch.bool, device=dev)
        self.prompt_len = torch.zeros((), dtype=torch.long, device=dev)
        self.ao_idx = torch.zeros(n_res, dtype=torch.long, device=dev)
        self.ao_valid = torch.zeros(n_res, dtype=torch.bool, device=dev)
        self.turn_ar = torch.arange(self.max_new_tokens, dtype=torch.long, device=dev)
        # two-part layout: resident rows before P - 1 are gathered, [P - 1, seq_len] in place
        self.ao_hist = torch.zeros(n_res - 1, dtype=torch.long, device=dev)
        self.turn_start = torch.zeros(1, dtype=torch.int32, device=dev)

    # ------------------------------------------------------------------ setup
    def bucket_for(self, need: int) -> int:
        for b in self.buckets:
            if b >= need:
                return b
        raise ValueError(f"{need} rows do not fit the largest bucket {self.buckets[-1]}")

    def _load_reply_state(self) -> int:
        """Rewind the prefix decoder and load the per-reply positions; return P."""
        d = self.decoder
        if d.cache is not self.cache:
            raise RuntimeError("the decoder's cache was replaced; build a new GraphDecoder")
        d.rewind()
        P = d.prefix_len + 1
        self.seq_len.fill_(P - 1)
        rd = self.model.model.rope_deltas
        self.rope_delta.copy_(rd.reshape(-1)[:1].to(self.device) if rd is not None
                              else torch.zeros(1, dtype=torch.long, device=self.device))
        self.tok.copy_(d.last_token)
        return P

    def _load_resident(self, P: int) -> torch.Tensor:
        """Resident positions and the routed mask of a P-token prompt; returns the
        resident mask [P] (CPU)."""
        mask = torch.from_numpy(self.resident.mask(P))
        ao = mask.nonzero().flatten()
        if ao.numel() > self.ao_idx.numel():
            raise AssertionError("resident set larger than its buffer")
        self.ao_idx.zero_()
        self.ao_valid.zero_()
        self.ao_idx[:ao.numel()].copy_(ao)
        self.ao_valid[:ao.numel()] = True
        self.routed.zero_()
        self.routed[:P].copy_(~mask)
        self.prompt_len.fill_(P)
        return mask

    def _prepare(self, sparse: bool) -> int:
        """Load the per-reply state; return P (the prompt length)."""
        P = self._load_reply_state()
        self._compact = False
        if sparse:
            if self.scorer is None:
                raise ValueError("sparse decode needs an Indexer")
            mask = self._load_resident(P)
            self._compact = (P - int(mask.sum()) >= self.budget
                             and int(mask[:P - 1].sum()) == self.ao_hist.numel())
            if self._compact:
                self.ao_hist.copy_(mask[:P - 1].nonzero().flatten())
                self.turn_start.fill_(P - 1)
            for i, layer in enumerate(self.cache.layers):          # new prompt rows only
                self.scorer.sync_layer(i, layer.keys, P - 1)
        return P

    # ------------------------------------------------------------------ the step
    def _step(self, sparse: bool, S: int) -> None:
        from transformers.models.qwen3_vl.modeling_qwen3_vl import apply_rotary_pos_emb

        lm, D = self.lm, self.head_dim
        h = lm.embed_tokens(self.tok)                                       # [1, 1, H]
        pos = (self.seq_len + self.rope_delta).view(1, 1, 1).expand(3, 1, 1)
        cos, sin = lm.rotary_emb(h, pos)                                    # [1, 1, D]
        wrow = self.seq_len.view(1)
        L32 = (self.seq_len + 1).to(torch.int32).view(1)
        fixed = self._fixed_kept() if sparse and not self._compact else None
        for i, layer in enumerate(lm.layers):
            at = layer.self_attn
            x = layer.input_layernorm(h)
            q = at.q_norm(at.q_proj(x).view(1, 1, -1, D))                   # [1, 1, Hq, D]
            k = at.k_norm(at.k_proj(x).view(1, 1, -1, D))                   # [1, 1, Hkv, D]
            v = at.v_proj(x).view(1, 1, -1, D)
            q, k = apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=2)
            cl = self.cache.layers[i]
            cl.kbuf.index_copy_(2, wrow, k.transpose(1, 2))
            cl.vbuf.index_copy_(2, wrow, v.transpose(1, 2))
            if sparse:
                o = self._sparse_attend(i, q, cl, S, fixed)
            else:
                o = self.attend(q, cl.kbuf.transpose(1, 2)[:, :S],
                                cl.vbuf.transpose(1, 2)[:, :S], L32, self.scaling)
            h = h + at.o_proj(o.reshape(1, 1, -1))
            h = h + layer.mlp(layer.post_attention_layernorm(h))
        logits = self.model.lm_head(lm.norm(h))[0, -1]
        self.logits.copy_(logits)
        self.tok.copy_(logits.argmax().view(1, 1))
        self.seq_len.add_(1)

    def _select(self, i: int, q, ibuf, S: int):
        """Indexer top-``min(B, S)`` of layer ``i``: (scores, positions)."""
        qi = (q.reshape(1, -1).float() @ self.wq_t).to(self.score_dtype)    # [1, d_r]
        r = (qi @ ibuf[:S].T)[0].float()
        r = r.masked_fill(~self.routed[:S], float("-inf"))
        return r, torch.topk(r, min(self.budget, S), sorted=False)

    def _fixed_kept(self):
        """Resident and this turn's positions with their validity (shared by all layers)."""
        L = self.seq_len + 1
        turn = self.prompt_len + self.turn_ar
        return torch.cat([self.ao_idx, turn]), torch.cat([self.ao_valid, turn < L])

    def _sparse_attend(self, i, q, cl, S, fixed):
        _, (vals, sel) = self._select(i, q, cl.ibuf[0], S)
        if self._compact:
            return self._two_part_attend(q, cl, S, sel)
        idx = torch.cat([sel, fixed[0]])
        valid = torch.cat([torch.isfinite(vals), fixed[1]])
        key = torch.sort(torch.where(valid, idx, torch.full_like(idx, self.C))).values
        n = valid.sum(dtype=torch.int32).view(1)
        key = key.clamp_max(self.C - 1)                  # invalid tail: any in-range row
        kg, vg = gather_kv(cl.kbuf, cl.vbuf, key)
        return self.attend(q, kg, vg, n, self.scaling)

    def _two_part_attend(self, q, cl, S, sel):
        """Gathered top-B + resident rows before P - 1, merged with this turn's rows
        [P - 1, seq_len] read in place."""
        key = torch.cat([sel, self.ao_hist])
        kg, vg = gather_kv(cl.kbuf, cl.vbuf, key)
        n = torch.full((1,), key.numel(), dtype=torch.int32, device=self.device)
        o1, l1 = attend_lse(self.backend, q, kg, vg, n, self.scaling)
        L32 = (self.seq_len + 1).to(torch.int32).view(1)
        o2, l2 = attend_lse(self.backend, q, cl.kbuf.transpose(1, 2)[:, :S],
                            cl.vbuf.transpose(1, 2)[:, :S], L32, self.scaling,
                            leftpad=self.turn_start, num_splits=1)
        return merge_partials(o1, l1, o2, l2)

    # ------------------------------------------------------------------ graphs
    def _graph(self, sparse: bool, S: int):
        key = ("dense" if not sparse else "sparse-2part" if self._compact else "sparse", S)
        g = self._graphs.get(key)
        if g is None:
            g = self._graphs[key] = self._capture(lambda: self._step(sparse, S))
        return g

    def _capture(self, step) -> torch.cuda.CUDAGraph:
        saved = (self.seq_len.clone(), self.tok.clone())
        s = torch.cuda.Stream(device=self.device)
        s.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(s):
            for _ in range(2):                       # warm up kernels / autotuning
                step()
        torch.cuda.current_stream(self.device).wait_stream(s)
        if self._pool is None:
            self._pool = torch.cuda.graph_pool_handle()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, pool=self._pool):
            step()
        self.seq_len.copy_(saved[0])                 # warm-up wrote rows past the prompt;
        self.tok.copy_(saved[1])                     # the reply overwrites them
        return g

    def _replay(self, g, sparse: bool, S: int, i: int) -> None:
        """One decode token: replay ``g`` or run the step eagerly (``g is None``)."""
        if g is not None:
            g.replay()
        else:
            self._step(sparse, S)

    def _after_reply(self) -> None:
        """Hook run after every reply (the offload decoder prefetches here)."""

    # ------------------------------------------------------------------ decode
    @torch.inference_mode()
    def generate(self, sparse: bool = False, use_graph: bool = True, tokenizer=None,
                 max_new_tokens: int | None = None) -> Generation:
        """Greedy reply to the current prompt; the cache is left at ``prompt[:-1]``.

        ``max_new_tokens`` (<= the constructor's) caps this reply; the bucket is still
        chosen for the constructor's maximum, so every reply reuses the same graphs.
        """
        n_max = self.max_new_tokens if max_new_tokens is None else int(max_new_tokens)
        if not 1 <= n_max <= self.max_new_tokens:
            raise ValueError(f"max_new_tokens {n_max} outside [1, {self.max_new_tokens}]")
        cuda = self.device.type == "cuda"
        tp = Timer(cuda)
        prepare_start = time.perf_counter()
        P = self._prepare(sparse)
        self.last_prepare_ms = tp.stop()        # per-reply setup (Indexer keys of new rows)
        self.last_prepare_wall_ms = (time.perf_counter() - prepare_start) * 1000
        S = self.bucket_for(P - 1 + self.max_new_tokens)
        g = self._graph(sparse, S) if use_graph else None
        eos = self.decoder.eos
        out: list[int] = []
        t = Timer(cuda)
        decode_start = time.perf_counter()
        for i in range(n_max):
            self._replay(g, sparse, S, i)
            nxt = int(self.tok)
            out.append(nxt)
            if nxt in eos:
                break
        ms = t.stop()
        self.last_decode_wall_ms = (time.perf_counter() - decode_start) * 1000
        self.last_bucket = S
        self._after_reply()
        truncated = bool(out and out[-1] not in eos)
        name = "dense" if not sparse else f"sparse@{self.budget}"
        text = tokenizer.decode(out, skip_special_tokens=True) if tokenizer else ""
        return Generation(variant=name, token_ids=out, text=text, n_tokens=len(out),
                          truncated=truncated, decode_ms=ms)

    @torch.inference_mode()
    def decode_forced(self, tokens, sparse: bool = False, use_graph: bool = True) -> dict:
        """Teacher-forced decode of ``tokens`` for timing, so every mode does the same work.
        Returns the timings and how often the argmax equals the forced token."""
        n = len(tokens)
        if not 1 <= n <= self.max_new_tokens:
            raise ValueError(f"{n} forced tokens outside [1, {self.max_new_tokens}]")
        forced = torch.as_tensor(list(tokens), dtype=torch.long, device=self.device)
        cuda = self.device.type == "cuda"
        tp = Timer(cuda)
        P = self._prepare(sparse)
        prepare_ms = tp.stop()
        S = self.bucket_for(P - 1 + self.max_new_tokens)
        g = self._graph(sparse, S) if use_graph else None
        agree = 0
        first_ms = 0.0
        argmax: list[int] = []
        t = Timer(cuda)
        for i in range(n):
            if i:
                self.tok.copy_(forced[i - 1].view(1, 1))
            self._replay(g, sparse, S, i)
            argmax.append(int(self.tok))
            agree += argmax[-1] == int(tokens[i])
            if i == 0:
                first_ms = t.stop()
                t = Timer(cuda)
        rest_ms = t.stop() if n > 1 else 0.0
        self.last_bucket = S
        self._after_reply()
        return {"prepare_ms": prepare_ms, "first_ms": first_ms, "rest_ms": rest_ms,
                "n_tokens": n, "n_agree": agree, "bucket": S, "argmax": argmax}
