"""KV offload for Indexer-sparse decoding (optional).

The full KV cache lives in page-locked host memory and only the rows sparse decoding
reads are fetched to the GPU, giving the same tokens as the GPU-resident cache.
"""
from __future__ import annotations

import ctypes

import torch
import triton
import triton.language as tl
from transformers.cache_utils import Cache, DynamicLayer

from .cuda_graph import GraphDecoder
from .offload_defaults import DEFAULT_CAND, DEFAULT_WS_ROWS
from .sparse_attention import attend_lse, merge_partials


# --------------------------------------------------------------------------- #
# zero-copy row gather
@triton.jit
def _fetch_rows(src_ptr, pos_ptr, dst_ptr, slot_ptr, ROW: tl.constexpr):
    """dst[slot[i]] = src[pos[i]] for slot[i] >= 0; one program per row of ROW int32."""
    pid = tl.program_id(0)
    s = tl.load(slot_ptr + pid)
    p = tl.load(pos_ptr + pid)
    ok = s >= 0
    s = tl.where(ok, s, 0).to(tl.int64)
    p = tl.where(ok, p, 0).to(tl.int64)
    offs = tl.arange(0, ROW)
    m = (offs < ROW) & ok
    x = tl.load(src_ptr + p * ROW + offs, mask=m)
    tl.store(dst_ptr + s * ROW + offs, x, mask=m)


@triton.jit
def _resolve(sel_ptr, val_ptr, slot_of_ptr, slot_pos_ptr, ws_n_ptr, dst_ptr, n_miss_ptr,
             n_over_ptr, K, WS_BASE: tl.constexpr, WS_ROWS: tl.constexpr,
             BLOCK: tl.constexpr):
    """Find which selected rows are missing on the GPU and assign them slots (one layer,
    one token)."""
    offs = tl.arange(0, BLOCK)
    m = offs < K
    sel = tl.load(sel_ptr + offs, mask=m, other=0)
    v = tl.load(val_ptr + offs, mask=m, other=float("-inf")).to(tl.float32)
    ok = m & (v > float("-inf")) & (v < float("inf"))
    s = tl.load(slot_of_ptr + sel, mask=ok, other=-1)
    sp = tl.load(slot_pos_ptr + tl.maximum(s, 0), mask=ok & (s >= 0), other=-1)
    wsn = tl.load(ws_n_ptr)
    hit = ok & (s >= 0) & (sp == sel) & (s < WS_BASE + wsn)
    n_need = tl.sum((ok & ~hit).to(tl.int64), axis=0)
    over = wsn + n_need > WS_ROWS
    hit = hit & ~(over & (s >= WS_BASE))
    miss = ok & ~hit
    base = tl.where(over, 0, wsn)
    c = tl.cumsum(miss.to(tl.int64), axis=0)
    dst = tl.where(miss, WS_BASE + base + c - 1, -1)
    tl.store(dst_ptr + offs, dst, mask=m)
    tl.store(slot_of_ptr + sel, dst, mask=miss)
    tl.store(slot_pos_ptr + tl.maximum(dst, 0), sel, mask=miss)
    nm = tl.sum(miss.to(tl.int64), axis=0)
    tl.store(ws_n_ptr, base + nm)
    tl.store(n_miss_ptr, tl.load(n_miss_ptr) + nm)
    tl.store(n_over_ptr, tl.load(n_over_ptr) + over.to(tl.int64))


class _Ptr:
    """A raw device-visible address handed to Triton (host memory over UVA)."""

    def __init__(self, ptr: int, dtype: torch.dtype = torch.int32):
        self.ptr, self.dtype = int(ptr), dtype

    def data_ptr(self) -> int:
        return self.ptr


def fetch_rows(src, pos: torch.Tensor, dst: torch.Tensor, slot: torch.Tensor, row_i32: int):
    """Copy rows ``src[pos[i]]`` to ``dst[slot[i]]`` where ``slot[i] >= 0``.

    ``src`` is a `_Ptr` or tensor of rows of ``row_i32`` int32; ``dst`` an int32 view.
    ``pos`` / ``slot`` int64 of the same length (masked lanes may hold anything).
    """
    n = pos.numel()
    if n:
        _fetch_rows[(n,)](src, pos, dst, slot, ROW=row_i32, num_warps=4)


# --------------------------------------------------------------------------- #
# page-locked host memory
def _cudart():
    try:
        return torch.cuda.cudart()
    except Exception:          # noqa: BLE001
        return None


def register_host(t: torch.Tensor) -> None:
    """Page-lock ``t`` (CPU, contiguous) in place."""
    nbytes = t.numel() * t.element_size()
    rt = _cudart()
    if rt is not None and hasattr(rt, "cudaHostRegister"):
        err = rt.cudaHostRegister(t.data_ptr(), nbytes, 0)
    else:
        lib = ctypes.CDLL("libcudart.so")
        err = lib.cudaHostRegister(ctypes.c_void_p(t.data_ptr()), ctypes.c_size_t(nbytes),
                                   ctypes.c_uint(0))
    code = int(getattr(err, "value", err))
    if code != 0:
        raise RuntimeError(f"cudaHostRegister of {nbytes / 2**30:.1f} GiB failed: {err}")


def unregister_host(t: torch.Tensor) -> None:
    rt = _cudart()
    if rt is not None and hasattr(rt, "cudaHostUnregister"):
        rt.cudaHostUnregister(t.data_ptr())
    else:
        ctypes.CDLL("libcudart.so").cudaHostUnregister(ctypes.c_void_p(t.data_ptr()))


# --------------------------------------------------------------------------- #
class OffloadKVLayer(DynamicLayer):
    """One layer's view of an `OffloadKVCache` (lengths; storage is the cache's)."""

    def __init__(self, cache: "OffloadKVCache", idx: int):
        super().__init__()
        self._c = cache
        self.idx = idx
        self.length = 0
        self.indexer_length = 0
        self.dtype, self.device = cache.dtype, cache.device
        self.is_initialized = True
        empty = torch.empty(1, cache.hkv, 0, cache.head_dim, dtype=cache.dtype,
                            device=cache.device)
        self.keys = self.values = empty            # never read; transformers checks presence

    def update(self, key_states: torch.Tensor, value_states: torch.Tensor, *args, **kwargs):
        """Append ``n`` tokens; return K / V views ``[1, Hkv, length + n, D]``."""
        c, i = self._c, self.idx
        if key_states.shape[0] != 1:
            raise ValueError("batch size 1 only")
        n = key_states.shape[-2]
        a, end = self.length, self.length + n
        if end > c.capacity:
            raise RuntimeError(f"offloaded KV cache is full: {a} + {n} > {c.capacity}")
        cur = torch.cuda.current_stream(c.device)
        buf = c.stage[i % 2]
        ev = c._loaded[i]
        c._loaded[i] = None
        if ev is not None:
            cur.wait_event(ev)
        elif a > 0:                                  # not prefetched: load synchronously
            cur.wait_stream(c.copy_stream)
            buf[:a].copy_(c.host[i, :a], non_blocking=True)
            c.n_sync_loads += 1
        buf[a:end, 0].copy_(key_states[0].transpose(0, 1))
        buf[a:end, 1].copy_(value_states[0].transpose(0, 1))
        if c.ibuf is not None:
            if c.k_proj is None:
                raise RuntimeError("cache has Indexer keys but no k_proj (build the decoder first)")
            c.ibuf[i, a:end].copy_(c.k_proj(buf[a:end, 0].reshape(n, -1)))
            self.indexer_length = end
            # projected segments since the last decode (see OffloadKVCache.resync_indexer)
            if c._pend[i] is None:
                c._pend[i] = [a, 1]
            else:
                c._pend[i][0] = min(c._pend[i][0], a)
                c._pend[i][1] += 1
        ev_w = torch.cuda.Event()
        ev_w.record(cur)              # new rows written; layer i - 1 has finished attending
        cs = c.copy_stream
        cs.wait_event(ev_w)
        with torch.cuda.stream(cs):
            c.host[i, a:end].copy_(buf[a:end], non_blocking=True)        # write-back
            j = i + 1
            if j < c.n_layers:                                           # prefetch layer j
                lj = c.layers[j].length
                if lj > 0:
                    c.stage[j % 2][:lj].copy_(c.host[j, :lj], non_blocking=True)
                e = torch.cuda.Event()
                e.record(cs)
                c._loaded[j] = e
        if i == c.n_layers - 1:       # the host holds the whole prompt when forward returns
            cur.wait_stream(cs)
        self.length = end
        return (buf[:end, 0].permute(1, 0, 2).unsqueeze(0),
                buf[:end, 1].permute(1, 0, 2).unsqueeze(0))

    append = update

    @property
    def capacity(self) -> int:
        return self._c.capacity

    def get_seq_length(self) -> int:
        return self.length

    def get_max_length(self) -> int:
        return self.capacity

    def get_mask_sizes(self, query_length: int) -> tuple[int, int]:
        return self.length + query_length, 0

    def truncate(self, new_length: int) -> None:
        if not 0 <= new_length <= self.length:
            raise ValueError(f"cannot truncate a length-{self.length} cache to {new_length}")
        self.length = int(new_length)
        self.indexer_length = min(self.indexer_length, self.length)

    def crop(self, tokens_to_remove: int) -> None:
        if tokens_to_remove < 0:
            self.truncate(max(self.length + tokens_to_remove, 0))
        elif 0 < tokens_to_remove < self.length:
            self.truncate(tokens_to_remove)

    def reset(self) -> None:
        self.length = 0
        self.indexer_length = 0

    def batch_repeat_interleave(self, repeats: int) -> None:
        raise NotImplementedError

    def batch_select_indices(self, indices: torch.Tensor) -> None:
        raise NotImplementedError

    def reorder_cache(self, beam_idx) -> None:
        raise NotImplementedError


class OffloadKVCache(Cache):
    """Full KV in page-locked host memory + GPU staging for prefill + GPU Indexer keys."""

    # Same row blocks as the resident path (`IndexerScorer.sync_layer`).
    SYNC_BLOCK = 32768

    def __init__(self, num_layers: int, capacity: int, *, num_kv_heads: int, head_dim: int,
                 dtype: torch.dtype, device, indexer_dim: int | None = None,
                 indexer_dtype: torch.dtype | None = None, host_capacity: int | None = None):
        # ``capacity``: rows of the GPU buffers (staging, Indexer keys); ``host_capacity``:
        # rows of the host KV block (default ``capacity``), allocated and page-locked once.
        self.n_layers, self.capacity = int(num_layers), int(capacity)
        self.host_capacity = int(host_capacity or capacity)
        if self.host_capacity < self.capacity:
            raise ValueError("host_capacity must be >= capacity")
        self.hkv, self.head_dim, self.dtype = int(num_kv_heads), int(head_dim), dtype
        self.device = torch.device(device)
        self.row_i32 = 2 * self.hkv * self.head_dim * torch.empty((), dtype=dtype).element_size() // 4
        if self.row_i32 & (self.row_i32 - 1):
            # `_fetch_rows` copies a row with one tl.arange(0, ROW), which needs a power of 2
            raise ValueError(f"KV offload needs a power-of-2 row width (2 x {self.hkv} KV heads "
                             f"x {self.head_dim} x {dtype}: {self.row_i32} int32)")
        self.host = torch.empty(self.n_layers, self.host_capacity, 2, self.hkv, self.head_dim,
                                dtype=dtype)
        register_host(self.host)
        self.stage = [torch.empty(self.capacity, 2, self.hkv, self.head_dim, dtype=dtype,
                                  device=self.device) for _ in range(2)]
        self.ibuf = None
        if indexer_dim is not None:
            self.ibuf = torch.empty(self.n_layers, self.capacity, indexer_dim,
                                    dtype=indexer_dtype or dtype, device=self.device)
        self.indexer_dim = indexer_dim
        self.k_proj = None
        self.copy_stream = torch.cuda.Stream(device=self.device)
        self._loaded: list = [None] * self.n_layers
        self._pend: list = [None] * self.n_layers   # [first row, n segments] per layer
        self.n_sync_loads = 0
        super().__init__(layers=[OffloadKVLayer(self, i) for i in range(self.n_layers)])

    @classmethod
    def from_config(cls, config, capacity: int, *, dtype: torch.dtype, device,
                    indexer_dim: int | None = None,
                    indexer_dtype: torch.dtype | None = None,
                    host_capacity: int | None = None) -> "OffloadKVCache":
        tc = config.get_text_config(decoder=True) if hasattr(config, "get_text_config") else config
        head_dim = getattr(tc, "head_dim", None) or tc.hidden_size // tc.num_attention_heads
        return cls(tc.num_hidden_layers, capacity, num_kv_heads=tc.num_key_value_heads,
                   head_dim=head_dim, dtype=dtype, device=device, indexer_dim=indexer_dim,
                   indexer_dtype=indexer_dtype, host_capacity=host_capacity)

    # ------------------------------------------------------------------ API
    def update(self, key_states, value_states, layer_idx: int, *args, **kwargs):
        return self.layers[layer_idx].update(key_states, value_states)

    def host_row_ptr(self, layer: int) -> _Ptr:
        """Device-visible address of layer ``layer``'s host rows (int32 rows)."""
        return _Ptr(self.host[layer].data_ptr())

    def prefetch_first(self) -> None:
        """Stream layer 0's history into its staging buffer ahead of the next prefill
        (called after a reply; in deployment the environment step hides it)."""
        cs = self.copy_stream
        cs.wait_stream(torch.cuda.current_stream(self.device))
        l0 = self.layers[0].length
        with torch.cuda.stream(cs):
            if l0 > 0:
                self.stage[0][:l0].copy_(self.host[0, :l0], non_blocking=True)
            e = torch.cuda.Event()
            e.record(cs)
        self._loaded[0] = e

    def truncate(self, new_length: int) -> None:
        for layer in self.layers:
            layer.truncate(min(new_length, layer.length))

    def resync_indexer(self, upto: int) -> None:
        """Re-project the Indexer keys of a long or chunked prefill so they match the resident
        path bit for bit."""
        for i in range(self.n_layers):
            pend, self._pend[i] = self._pend[i], None
            if pend is None:
                continue
            a0, nseg = pend
            if nseg == 1 and upto - a0 <= self.SYNC_BLOCK:
                continue
            buf = self.stage[0]
            torch.cuda.current_stream(self.device).wait_stream(self.copy_stream)
            for a in range(a0, upto, self.SYNC_BLOCK):
                b = min(upto, a + self.SYNC_BLOCK)
                buf[:b - a].copy_(self.host[i, a:b])
                self.ibuf[i, a:b].copy_(self.k_proj(buf[:b - a, 0].reshape(b - a, -1)))
            self._loaded[0] = None                    # stage[0] was overwritten

    @property
    def host_bytes(self) -> int:
        return self.host.numel() * self.host.element_size()

    def gpu_bytes(self) -> int:
        ts = list(self.stage) + ([self.ibuf] if self.ibuf is not None else [])
        return sum(t.numel() * t.element_size() for t in ts)

    def close(self) -> None:
        if self.host is not None:
            torch.cuda.synchronize(self.device)
            unregister_host(self.host)
            self.host = None


# --------------------------------------------------------------------------- #
class OffloadGraphDecoder(GraphDecoder):
    """`GraphDecoder`'s sparse decoding over an `OffloadKVCache`: same selection and
    kernels, rows fetched from host memory on demand."""

    def __init__(self, decoder, *, indexer, resident, backend: str = "flash",
                 budget: int = 2048, buckets=None, score_dtype: torch.dtype = torch.bfloat16,
                 max_new_tokens: int | None = None, cand: int = DEFAULT_CAND,
                 ws_rows: int = DEFAULT_WS_ROWS):
        self.decoder = decoder
        self.model = decoder.model
        self.cache = decoder.cache
        if not isinstance(self.cache, OffloadKVCache):
            raise TypeError("OffloadGraphDecoder needs the decoder to run on an OffloadKVCache")
        if self.cache.ibuf is None:
            raise ValueError("the OffloadKVCache needs an Indexer key buffer (indexer_dim)")
        if resident is None or resident.tail_window < 1:
            raise ValueError("sparse decode needs a resident spec with tail_window >= 1")
        if ws_rows < budget:
            raise ValueError("ws_rows must be >= budget (one token's misses must fit)")
        self._init_common(backend, buckets, max_new_tokens, self.cache.device)
        dev = self.device
        self.indexer, self.resident = indexer, resident
        self.budget, self.score_dtype = int(budget), score_dtype
        self.scorer = None
        self.wq_t = indexer.w_q.weight.detach().float().t().contiguous().to(dev)
        wk = indexer.w_k.weight.detach().to(dev)
        idt = self.cache.ibuf.dtype
        # same GEMM as IndexerScorer.sync_layer: rows.float() @ W_k.float().T
        self.cache.k_proj = lambda rows, w=wk: (rows.float() @ w.float().T).to(idt)
        self._init_sparse_state()
        n_res = self.ao_idx.numel()

        # slot buffer and maps
        L, c = self.cache.n_layers, self.cache
        self.cand = int(min(cand, self.C))
        self.ws_rows = int(ws_rows)
        self.ao_base = self.cand
        self.turn_base = self.ao_base + n_res
        self.ws_base = self.turn_base + self.max_new_tokens
        self.M = self.ws_base + self.ws_rows
        self.slots = torch.empty(L, self.M, 2, c.hkv, c.head_dim, dtype=c.dtype, device=dev)
        self.slot_of = torch.full((L, self.C + 1), -1, dtype=torch.long, device=dev)
        self.slot_pos = torch.full((L, self.M + 1), -1, dtype=torch.long, device=dev)
        self.ws_n = torch.zeros(L, dtype=torch.long, device=dev)
        self.turn_off = torch.zeros((), dtype=torch.long, device=dev)
        self.cand_ar = torch.arange(self.cand, dtype=torch.long, device=dev)
        self.n_miss = torch.zeros(L, dtype=torch.long, device=dev)
        self.n_over = torch.zeros(L, dtype=torch.long, device=dev)
        self.n_cand = torch.zeros(L, dtype=torch.long, device=dev)
        self._host_ptr = [c.host_row_ptr(i) for i in range(L)]
        self._slot_i32 = [self.slots[i].view(self.M, -1).view(torch.int32) for i in range(L)]
        self._P = None
        self._first = False
        self._dst = torch.empty(self.budget, dtype=torch.long, device=dev)
        # two-part layout: the resident rows below P - 1 sit in slots ao_base + [0, n_res - 1)
        self._ao_slots = self.ao_base + torch.arange(n_res - 1, dtype=torch.long, device=dev)
        self._turn_base_i32 = torch.tensor([self.turn_base], dtype=torch.int32, device=dev)
        self._block = triton.next_power_of_2(self.budget)
        # prefetch layer 0 for the next prefill after every reply; a caller timing
        # several replies of one prompt turns this off and calls cache.prefetch_first()
        self.auto_prefetch = True
        self.last_stats: dict = {}

    def gpu_bytes(self) -> int:
        ts = (self.slots, self.slot_of, self.slot_pos)
        return sum(t.numel() * t.element_size() for t in ts)

    # ------------------------------------------------------------------ setup
    def _prepare(self, sparse: bool) -> int:
        if not sparse:
            raise ValueError("OffloadGraphDecoder decodes sparsely only")
        P = self._load_reply_state()
        if P - 1 + self.max_new_tokens > self.C:
            raise ValueError("prompt + max_new_tokens exceed the cache capacity")
        mask = self._load_resident(P)
        ao = mask.nonzero().flatten()
        self.cache.resync_indexer(P - 1)
        self._P = P
        self._ao_hist = ao[ao < P - 1].to(self.device)
        self._compact = (P - int(mask.sum()) >= self.budget
                         and self._ao_hist.numel() == self._ao_slots.numel())
        self._reset_residency()
        return P

    def _reset_residency(self) -> None:
        """Empty slot maps; resident rows read from the host; this turn mapped."""
        P, dev = self._P, self.device
        self.slot_of.fill_(-1)
        self.slot_pos.fill_(-1)
        self.ws_n.zero_()
        self.n_miss.zero_()
        self.n_over.zero_()
        self.n_cand.zero_()
        ao = self._ao_hist
        if ao.numel():
            s = self.ao_base + torch.arange(ao.numel(), device=dev)
            self.slot_of[:, ao] = s
            self.slot_pos[:, s] = ao
            for i in range(self.cache.n_layers):
                fetch_rows(self._host_ptr[i], ao, self._slot_i32[i], s, self.cache.row_i32)
        tpos = torch.arange(P - 1, min(P - 1 + self.max_new_tokens, self.C), device=dev)
        ts = self.turn_base + torch.arange(tpos.numel(), device=dev)
        self.slot_of[:, tpos] = ts
        self.slot_pos[:, ts] = tpos
        self.turn_off.fill_(self.turn_base - (P - 1))
        self._first = True

    def read_stats(self) -> dict:
        """Rows read at the first token (candidates) and on demand, working-set restarts
        (all layers, this reply). One host sync."""
        return {"cand_rows": int(self.n_cand.sum()), "miss_rows": int(self.n_miss.sum()),
                "ws_restarts": int(self.n_over.sum())}

    # ------------------------------------------------------------------ the step
    def _step(self, sparse: bool, S: int) -> None:
        from transformers.models.qwen3_vl.modeling_qwen3_vl import apply_rotary_pos_emb

        first, self._first = self._first, False
        lm, D = self.lm, self.head_dim
        h = lm.embed_tokens(self.tok)
        pos = (self.seq_len + self.rope_delta).view(1, 1, 1).expand(3, 1, 1)
        cos, sin = lm.rotary_emb(h, pos)
        wslot = (self.seq_len + self.turn_off).view(1)
        fixed = None if self._compact else self._fixed_kept()
        for i, layer in enumerate(lm.layers):
            at = layer.self_attn
            x = layer.input_layernorm(h)
            q = at.q_norm(at.q_proj(x).view(1, 1, -1, D))
            k = at.k_norm(at.k_proj(x).view(1, 1, -1, D))
            v = at.v_proj(x).view(1, 1, -1, D)
            q, k = apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=2)
            self.slots[i].index_copy_(0, wslot, torch.stack([k[0, 0], v[0, 0]])[None])
            o = self._offload_attend(i, q, S, fixed, first)
            h = h + at.o_proj(o.reshape(1, 1, -1))
            h = h + layer.mlp(layer.post_attention_layernorm(h))
        logits = self.model.lm_head(lm.norm(h))[0, -1]
        self.logits.copy_(logits)
        self.tok.copy_(logits.argmax().view(1, 1))
        self.seq_len.add_(1)

    def _offload_attend(self, i, q, S, fixed, first):
        C, row = self.C, self.cache.row_i32
        so, sp = self.slot_of[i], self.slot_pos[i]
        r, (vals, sel) = self._select(i, q, self.cache.ibuf[i], S)
        if first:                                     # bulk read of the candidate set
            cv, cpos = torch.topk(r, min(self.cand, S), sorted=False)
            cok = torch.isfinite(cv)
            cs = self.cand_ar[:cpos.numel()]
            dst = torch.where(cok, cs, -1)
            fetch_rows(self._host_ptr[i], cpos, self._slot_i32[i], dst, row)
            so.index_put_((torch.where(cok, cpos, C),), cs)
            sp.index_put_((cs,), torch.where(cok, cpos, -1))
            self.n_cand[i] += cok.sum()
        ok = torch.isfinite(vals)
        dst = self._dst                               # one Triton program: hits, misses, slots
        _resolve[(1,)](sel, vals, so, sp, self.ws_n[i:i + 1], dst, self.n_miss[i:i + 1],
                       self.n_over[i:i + 1], sel.numel(), WS_BASE=self.ws_base,
                       WS_ROWS=self.ws_rows, BLOCK=self._block, num_warps=8)
        fetch_rows(self._host_ptr[i], sel, self._slot_i32[i], dst, row)
        if self._compact:
            return self._two_part_slots(i, q, so, sel)
        idx = torch.cat([sel, fixed[0]])
        valid = torch.cat([ok, fixed[1]])
        key = torch.sort(torch.where(valid, idx, torch.full_like(idx, C))).values
        n = valid.sum(dtype=torch.int32).view(1)
        ks = so[key].clamp_min(0)                     # invalid tail: dummy column, any slot
        g = self.slots[i].index_select(0, ks)                                # [n, 2, Hkv, D]
        return self.attend(q, g[:, 0].unsqueeze(0), g[:, 1].unsqueeze(0), n, self.scaling)

    def _two_part_slots(self, i, q, so, sel):
        """Two-part kept set over the slot buffer (see `engine.cuda_graph`)."""
        ks = torch.cat([so[sel], self._ao_slots])                     # all valid, any order
        g = self.slots[i].index_select(0, ks)                                # [n, 2, Hkv, D]
        n = torch.full((1,), ks.numel(), dtype=torch.int32, device=self.device)
        o1, l1 = attend_lse(self.backend, q, g[:, 0].unsqueeze(0), g[:, 1].unsqueeze(0), n,
                            self.scaling)
        # this turn's slots [turn_base, seq_len + turn_off]; one split, as the resident path
        end = (self.seq_len + self.turn_off + 1).to(torch.int32).view(1)
        o2, l2 = attend_lse(self.backend, q, self.slots[i][:, 0].unsqueeze(0),
                            self.slots[i][:, 1].unsqueeze(0), end, self.scaling,
                            leftpad=self._turn_base_i32, num_splits=1)
        return merge_partials(o1, l1, o2, l2)

    # ------------------------------------------------------------------ graphs
    def _graph(self, sparse: bool, S: int):
        """Two graphs: the first token (candidate read) and every later token."""
        if not sparse:
            raise ValueError("OffloadGraphDecoder decodes sparsely only")
        out = []
        for first in (True, False):
            key = ("first" if first else "rest", S, self._compact)
            if key not in self._graphs:
                self._graphs[key] = self._capture_phase(first, S)
            out.append(self._graphs[key])
        return tuple(out)

    def _capture_phase(self, first: bool, S: int) -> torch.cuda.CUDAGraph:
        def step():
            self._first = first
            self._step(True, S)
        g = self._capture(step)
        self._reset_residency()                       # warm-up / capture touched the maps
        return g

    def _replay(self, g, sparse: bool, S: int, i: int) -> None:
        if g is None:
            self._step(sparse, S)
        else:
            g[0 if i == 0 else 1].replay()

    def _after_reply(self) -> None:
        self.last_stats = self.read_stats()
        if self.auto_prefetch:
            self.cache.prefetch_first()

    def generate(self, sparse: bool = True, **kw):
        return super().generate(sparse=True, **kw)

    def decode_forced(self, tokens, sparse: bool = True, use_graph: bool = True) -> dict:
        out = super().decode_forced(tokens, sparse=True, use_graph=use_graph)
        out.update(self.last_stats)
        return out
