"""Sparse decode attention, the attention backends and Indexer scoring.

The kept K / V rows are gathered from the cache and attended with the same backend as
dense decoding (``flash``, ``sdpa`` or ``math``; more via `register_backend`).
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def flash_available() -> bool:
    try:
        from flash_attn import flash_attn_with_kvcache  # noqa: F401
    except ImportError:
        return False
    return True


def _flash(q, k, v, seqlens, scale):
    from flash_attn import flash_attn_with_kvcache
    return flash_attn_with_kvcache(q, k, v, cache_seqlens=seqlens, softmax_scale=scale,
                                   causal=False)


def _length_mask(seqlens, s: int, device) -> torch.Tensor:
    return torch.arange(s, device=device) < seqlens.to(torch.long)          # [S]


def _zero_tail(x, keep):
    """Rows past ``seqlens`` set to 0: a preallocated cache may hold NaN there, and a
    masked (zero-weight) NaN row still turns the output into NaN."""
    return torch.where(keep[None, :, None, None], x, torch.zeros((), dtype=x.dtype, device=x.device))


def _sdpa(q, k, v, seqlens, scale):
    keep = _length_mask(seqlens, k.shape[1], q.device)
    k, v = _zero_tail(k, keep), _zero_tail(v, keep)
    mask = keep[None, None, None, :]
    out = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2),
                                         v.transpose(1, 2), attn_mask=mask, scale=scale,
                                         enable_gqa=True)                   # [1, Hq, 1, D]
    return out.transpose(1, 2)


def _math(q, k, v, seqlens, scale):
    hq, d = q.shape[2], q.shape[3]
    hkv = k.shape[2]
    keep = _length_mask(seqlens, k.shape[1], q.device)
    k, v = _zero_tail(k, keep), _zero_tail(v, keep)
    qq = q[0, 0].float().view(hkv, hq // hkv, d)                            # [Hkv, n_rep, D]
    kk = k[0].float().transpose(0, 1)                                       # [Hkv, S, D]
    vv = v[0].float().transpose(0, 1)
    s = torch.matmul(qq, kk.transpose(1, 2)) * scale                        # [Hkv, n_rep, S]
    s = s.masked_fill(~keep, float("-inf"))
    out = torch.matmul(torch.softmax(s, dim=-1), vv)                        # [Hkv, n_rep, D]
    return out.reshape(1, 1, hq, d).to(q.dtype)


_BACKENDS = {"flash": _flash, "sdpa": _sdpa, "math": _math}


def register_backend(name: str, fn) -> None:
    """Register a decode-attention backend ``fn(q, k, v, seqlens, scale) -> out``."""
    _BACKENDS[name] = fn


def backends() -> tuple[str, ...]:
    return tuple(_BACKENDS)


def get_backend(name: str):
    """The ``attend`` function of one backend; ``flash`` must be importable."""
    if name not in _BACKENDS:
        raise ValueError(f"unknown decode-attention backend {name!r}; expected one of {backends()}")
    if name == "flash" and not flash_available():
        raise RuntimeError("flash backend needs flash-attn (flash_attn_with_kvcache)")
    return _BACKENDS[name]


def attend_lse(backend: str, q, k, v, seqlens, scale, leftpad=None, num_splits: int = 0):
    """Decode attention over rows ``[leftpad, seqlens)`` plus its log-sum-exp, used to merge
    the two parts of the kept set."""
    if backend == "flash":
        from flash_attn import flash_attn_with_kvcache
        return flash_attn_with_kvcache(q, k, v, cache_seqlens=seqlens, cache_leftpad=leftpad,
                                       softmax_scale=scale, causal=False, num_splits=num_splits,
                                       return_softmax_lse=True)
    hq, d = q.shape[2], q.shape[3]
    S, hkv = k.shape[1], k.shape[2]
    pos = torch.arange(S, device=q.device)
    keep = pos < seqlens.to(torch.long)
    if leftpad is not None:
        keep = keep & (pos >= leftpad.to(torch.long))
    qq = q[0, 0].float().view(hkv, hq // hkv, d)
    # rows outside the range may be uninitialised (NaN) in a preallocated cache
    z = torch.zeros((), dtype=torch.float32, device=q.device)
    kk = torch.where(keep[:, None, None], k[0].float(), z).transpose(0, 1)    # [Hkv, S, D]
    vv = torch.where(keep[:, None, None], v[0].float(), z).transpose(0, 1)
    sc = (qq @ kk.transpose(1, 2) * scale).masked_fill(~keep, float("-inf"))  # [Hkv, rep, S]
    lse = torch.logsumexp(sc, dim=-1)                                       # [Hkv, rep]
    out = torch.softmax(sc, dim=-1) @ vv                                    # [Hkv, rep, D]
    return out.reshape(1, 1, hq, d).to(q.dtype), lse.reshape(1, hq, 1)


def merge_partials(o1, lse1, o2, lse2):
    """Attention over the union of two disjoint row sets from the two partial results.
    o: [1, 1, H, D]; lse: [1, H, 1] (float32). Returns [1, 1, H, D] in o1's dtype."""
    l1, l2 = lse1.transpose(1, 2)[..., None], lse2.transpose(1, 2)[..., None]   # [1, 1, H, 1]
    m = torch.maximum(l1, l2)
    w1, w2 = torch.exp(l1 - m), torch.exp(l2 - m)
    return ((o1.float() * w1 + o2.float() * w2) / (w1 + w2)).to(o1.dtype)


class IndexerScorer:
    """Indexer keys ``W_k k`` stored next to the KV cache, projected incrementally (only new
    rows) before each reply."""

    def __init__(self, indexer, cache):
        self.indexer = indexer
        self.scale = 1.0 / math.sqrt(indexer.cfg.index_dim)
        d = indexer.cfg.index_dim
        for layer in cache.layers:
            if getattr(layer, "indexer_dim", None) != d:
                raise ValueError(f"cache layers need an Indexer key buffer of dim {d} "
                                 f"(StaticKVCache(..., indexer_dim={d}))")
        self.cache = cache

    @torch.no_grad()
    def sync_layer(self, layer: int, key: torch.Tensor, upto: int,
                   block: int = 32768) -> torch.Tensor:
        """Project the cached keys ``[indexer_length, upto)`` of one layer; return the
        layer's Indexer keys ``[upto, d_r]``. ``key`` [1, Hkv, L, D] is the layer's
        KV-cache view (L >= upto)."""
        cl = self.cache.layers[layer]
        have = cl.indexer_length
        if upto > key.shape[2]:
            raise ValueError(f"cannot project {upto} keys from a {key.shape[2]}-token cache")
        w = self.indexer.w_k.weight.float()
        for a in range(have, upto, block):
            b = min(upto, a + block)
            kk = key[0, :, a:b].transpose(0, 1).reshape(b - a, -1)      # [n, Hkv*D]
            kt = kk.float() @ w.T
            cl.update_indexer(kt.to(cl.ibuf.dtype)[None])
        return cl.ibuf[0, :upto]

def gather_kv(kbuf: torch.Tensor, vbuf: torch.Tensor, idx: torch.Tensor):
    """Rows ``idx`` of one layer's cache buffers [1, Hkv, C, D] -> two [1, n, Hkv, D]
    views in the backends' sequence-major layout."""
    kg = kbuf[0].index_select(1, idx)                                   # [Hkv, n, D]
    vg = vbuf[0].index_select(1, idx)
    return kg.transpose(0, 1)[None], vg.transpose(0, 1)[None]
