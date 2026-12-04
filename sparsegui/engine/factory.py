"""`Engine`: the single entry point of the inference engine.

    engine = Engine(model, attn="sparse", indexer=indexer, resident=resident)
    engine.prefill(inputs)                       # step 0
    gen = engine.generate(tokenizer=tok)         # sparse greedy reply
    gen = engine.generate(attn="dense")          # dense reply on the same cache
    engine.extend(next_inputs)                   # step 1: only the new segment

``offload=True`` keeps the KV cache in host memory (sparse decoding only).
"""
from __future__ import annotations

import argparse

import torch

from .offload_defaults import DEFAULT_CAND, DEFAULT_WS_ROWS

ATTN_MODES = ("dense", "sparse")


def add_offload_args(ap: argparse.ArgumentParser) -> None:
    g = ap.add_argument_group("KV offload")
    g.add_argument("--kv-offload", action="store_true",
                   help="keep the full KV in page-locked host memory; sparse decoding only")
    g.add_argument("--offload-cand", type=int, default=DEFAULT_CAND,
                   help="candidate rows per layer prefetched at the first token of a reply")
    g.add_argument("--offload-ws-rows", type=int, default=DEFAULT_WS_ROWS,
                   help="working-set rows per layer for on-demand reads")
    g.add_argument("--offload-host-capacity", type=int, default=None,
                   help="host rows (default: the cache capacity)")


def build_cache(config, capacity: int, *, offload: bool, dtype: torch.dtype, device,
                indexer_dim: int | None = None, indexer_dtype: torch.dtype | None = None,
                host_capacity: int | None = None):
    """A resident `StaticKVCache` or an `OffloadKVCache` of ``capacity`` rows."""
    if offload:
        from .offload import OffloadKVCache

        return OffloadKVCache.from_config(config, capacity, dtype=dtype, device=device,
                                          indexer_dim=indexer_dim, indexer_dtype=indexer_dtype,
                                          host_capacity=host_capacity)
    from .kv_cache import StaticKVCache

    return StaticKVCache.from_config(config, capacity, dtype=dtype, device=device,
                                     indexer_dim=indexer_dim, indexer_dtype=indexer_dtype)


def build_decoder(decoder, *, offload: bool, indexer=None, resident=None,
                  cand: int = DEFAULT_CAND, ws_rows: int = DEFAULT_WS_ROWS, **kw):
    """A CUDA-graph decoder over ``decoder.cache``.

    ``indexer=None`` gives the dense decoder (resident cache only). ``kw`` goes to the
    decoder (``backend``, ``budget``, ``buckets``, ``max_new_tokens``, ``score_dtype``).
    """
    if offload:
        if indexer is None:
            raise ValueError("KV offload supports Indexer-sparse decoding only")
        from .offload import OffloadGraphDecoder

        return OffloadGraphDecoder(decoder, indexer=indexer, resident=resident,
                                   cand=cand, ws_rows=ws_rows, **kw)
    from .cuda_graph import GraphDecoder

    return GraphDecoder(decoder, indexer=indexer, resident=resident, **kw)


class Engine:
    """KV cache + prefix-cached prefill + dense / sparse CUDA-graph decoding.

    ``capacity``: cache rows (prompt + ``max_new_tokens``). ``budget``: routed tokens per
    layer and query. ``backend``: decode attention kernel (`engine.sparse_attention`).
    ``use_graph=False`` runs the same step eagerly (debugging).
    """

    def __init__(self, model, *, attn: str = "sparse", indexer=None, resident=None,
                 capacity: int = 160_000, max_new_tokens: int = 2048, budget: int = 2048,
                 backend: str = "flash", buckets=None, offload: bool = False,
                 offload_cand: int = DEFAULT_CAND, offload_ws_rows: int = DEFAULT_WS_ROWS,
                 offload_host_capacity: int | None = None, use_graph: bool = True,
                 score_dtype: torch.dtype = torch.bfloat16):
        from sparsegui.utils import eos_ids

        from .decoder import SharedPrefixDecoder

        if attn not in ATTN_MODES:
            raise ValueError(f"attn must be one of {ATTN_MODES}, got {attn!r}")
        if attn == "sparse" and (indexer is None or resident is None):
            raise ValueError("attn='sparse' needs an indexer and a resident spec")
        if offload and attn != "sparse":
            raise ValueError("KV offload supports attn='sparse' only")
        self.model = model
        self.attn = attn
        self.offload = bool(offload)
        self.use_graph = bool(use_graph)
        dev = next(model.parameters()).device
        self.cache = build_cache(
            model.config, capacity, offload=self.offload, dtype=model.dtype, device=dev,
            indexer_dim=indexer.cfg.index_dim if indexer is not None else None,
            indexer_dtype=score_dtype, host_capacity=offload_host_capacity)
        self.prefix = SharedPrefixDecoder(model, eos_ids(model), max_new_tokens)
        self.prefix.cache = self.cache
        self._kw = dict(backend=backend, buckets=buckets, max_new_tokens=max_new_tokens,
                        budget=budget, score_dtype=score_dtype)
        self._offload_kw = dict(cand=offload_cand, ws_rows=offload_ws_rows)
        self.indexer, self.resident = indexer, resident
        self._decoders: dict[str, object] = {}
        if self.offload:
            # the offload cache projects Indexer keys during prefill with the decoder's
            # k_proj, so the decoder must exist before the first prefill
            self.decoder("sparse")

    def decoder(self, attn: str | None = None):
        """The CUDA-graph decoder of one mode (built on first use)."""
        attn = attn or self.attn
        if attn not in self._decoders:
            sparse = attn == "sparse"
            if sparse and self.indexer is None:
                raise ValueError("sparse decoding needs an indexer")
            if self.offload and not sparse:
                raise ValueError("an offloaded cache decodes sparsely only")
            self._decoders[attn] = build_decoder(
                self.prefix, offload=self.offload,
                indexer=self.indexer if sparse else None,
                resident=self.resident if sparse else None,
                **self._offload_kw, **self._kw)
        return self._decoders[attn]

    # ---------------------------------------------------------------- prefill
    def prefill(self, inputs: dict, chunk: int = 0) -> float:
        """Prefill a whole prompt (model inputs on the model's device). Returns ms.
        ``chunk > 0`` prefills in pieces of about that many tokens."""
        from .decoder import prefill_in_chunks

        if chunk > 0:
            return prefill_in_chunks(self.prefix, inputs, 0, chunk, cache=self.cache)
        return self.prefix.prefill(inputs, cache=self.cache)

    def extend(self, inputs: dict, prev_len: int | None = None, start: int | None = None) -> float:
        """Incremental prefill of the next step's full prompt (only the new segment is
        computed; ``pixel_values`` may hold only the new images). Returns ms."""
        return self.prefix.extend(inputs, prev_len, start=start)

    # ---------------------------------------------------------------- decode
    def generate(self, attn: str | None = None, tokenizer=None,
                 max_new_tokens: int | None = None):
        """Greedy reply to the prompt in the cache (`engine.decoder.Generation`)."""
        attn = attn or self.attn
        return self.decoder(attn).generate(sparse=attn == "sparse", use_graph=self.use_graph,
                                           tokenizer=tokenizer, max_new_tokens=max_new_tokens)

    def decode_forced(self, tokens, attn: str | None = None) -> dict:
        """Teacher-forced timing decode of ``tokens`` (`GraphDecoder.decode_forced`)."""
        attn = attn or self.attn
        return self.decoder(attn).decode_forced(tokens, sparse=attn == "sparse",
                                                use_graph=self.use_graph)

    def close(self) -> None:
        if self.offload:
            self.cache.close()
