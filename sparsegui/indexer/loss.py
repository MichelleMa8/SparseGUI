"""Indexer training loss (per-layer KL to the teacher) and selection metrics."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch

from .teacher import BLOCK_ELEMS, DecodeQueryCapture, teacher_rows, teacher_topk

KEY_BLOCK = 32768


def flat_keys(key: torch.Tensor, a: int, b: int) -> torch.Tensor:
    """key [Hkv, L, D] -> [b - a, Hkv * D] (the layout the Indexer's W_k reads)."""
    return key[:, a:b].transpose(0, 1).reshape(b - a, -1)


@torch.no_grad()
def project_keys(w_k: torch.Tensor, key: torch.Tensor, n: int, block: int = KEY_BLOCK,
                 dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """k~ = W_k k for positions 0..n-1 of one layer's cache, block by block: [n, d_r]."""
    out = torch.empty(n, w_k.shape[0], dtype=dtype, device=key.device)
    w = w_k.float()
    for a in range(0, n, block):
        b = min(n, a + block)
        out[a:b] = (flat_keys(key, a, b).float() @ w.T).to(dtype)
    return out


@torch.no_grad()
def accumulate_wk_grad(w_k: torch.nn.Parameter, g_kt: torch.Tensor, key: torch.Tensor,
                       block: int = KEY_BLOCK) -> None:
    """``w_k.grad += sum_s g_kt[s] k_s^T``, reading the keys from the cache in blocks."""
    n = g_kt.shape[0]
    acc = torch.zeros_like(w_k, dtype=torch.float32)
    for a in range(0, n, block):
        b = min(n, a + block)
        acc += g_kt[a:b].T @ flat_keys(key, a, b).float()
    acc = acc.to(w_k.dtype)
    if w_k.grad is None:
        w_k.grad = acc
    else:
        w_k.grad += acc


def kl_rows(p_bar: torch.Tensor, logq: torch.Tensor) -> torch.Tensor:
    """sum_s p (log p - log q) per row; 0 where p == 0 (also where log q = -inf)."""
    pos = p_bar > 0
    safe_p = torch.where(pos, p_bar, torch.ones_like(p_bar))
    safe_q = torch.where(pos, logq, torch.zeros_like(logq))
    return torch.where(pos, p_bar * (torch.log(safe_p) - safe_q), torch.zeros_like(p_bar)).sum(-1)


@dataclass
class LayerResult:
    loss: float                               # sum over rows of KL x weight (backpropagated)
    kl_mean: float                            # mean KL over the rows
    metrics: dict = field(default_factory=dict)   # per budget: recall / coverage sums over rows


def indexer_layer_loss(indexer, q_flat: torch.Tensor, key: torch.Tensor, prompt_len: int,
                       routed: torch.Tensor, p_bar: torch.Tensor, weight: float,
                       backward: bool = True, budgets: tuple[int, ...] = (),
                       teacher_top: dict | None = None, row_block: int | None = None,
                       key_block: int = KEY_BLOCK, block_elems: int = BLOCK_ELEMS) -> LayerResult:
    """KL between the teacher and the Indexer over the routed tokens of one layer (backward
    included unless ``backward=False``), plus selection metrics per budget."""
    P = int(prompt_len)
    T = q_flat.shape[0]
    routed = routed.to(device=q_flat.device, dtype=torch.bool)
    scale = 1.0 / math.sqrt(indexer.cfg.index_dim)
    kt = project_keys(indexer.w_k.weight, key, P, key_block)       # [P, d_r] fp32, no grad
    if backward:
        kt.requires_grad_(True)
    rows = row_block or max(1, block_elems // max(1, P))
    total, kl_sum = 0.0, 0.0
    metrics: dict[str, float] = {}

    def add(k, v):
        metrics[k] = metrics.get(k, 0.0) + float(v)

    n_routed = int(routed.sum())
    neg = ~routed
    for a in range(0, T, rows):
        b = min(T, a + rows)
        with torch.set_grad_enabled(backward):
            qt = indexer.w_q(q_flat[a:b].float())                   # [rows, d_r]
            r = ((qt @ kt.T) * scale).masked_fill(neg[None, :], float("-inf"))
            logq = torch.log_softmax(r, dim=-1)
            kl = kl_rows(p_bar[a:b], logq)
            loss = kl.sum() * weight
        if backward:
            loss.backward()
        total += float(loss.detach())
        kl_sum += float(kl.detach().sum())
        with torch.no_grad():
            rd = r.detach()
            for B in budgets:
                k = min(B, n_routed)
                if k <= 0:
                    continue
                sel = torch.topk(rd, k, dim=-1, sorted=False).indices      # [rows, k]
                add(f"coverage@{B}", torch.gather(p_bar[a:b], 1, sel).sum(-1).sum())
                if teacher_top is not None:
                    hit = torch.zeros(b - a, P, dtype=torch.bool, device=rd.device)
                    hit.scatter_(1, teacher_top[B][a:b], True)
                    add(f"recall@{B}", (torch.gather(hit, 1, sel).sum(-1).float() / k).sum())
        del r, logq, kl, loss
    if backward:
        accumulate_wk_grad(indexer.w_k.weight, kt.grad, key, key_block)
    return LayerResult(loss=total, kl_mean=kl_sum / max(T, 1), metrics=metrics)


# --------------------------------------------------------------------------- #
# one sample: all layers
# --------------------------------------------------------------------------- #
@dataclass
class SampleResult:
    n_queries: int
    prompt_len: int
    n_routed: int
    metrics: dict          # "loss", "kl", "coverage@B", "recall@B" (means over layers x queries)
    teacher: dict          # routed_share: teacher attention mass on routed tokens
    per_layer_kl: list     # [n_layers] mean KL


def train_sample(capture: DecodeQueryCapture, cache, indexer, prompt_len: int,
                 routed: torch.Tensor, backward: bool = True, budgets: tuple[int, ...] = (),
                 block_elems: int = BLOCK_ELEMS,
                 key_block: int = KEY_BLOCK) -> SampleResult:
    """Loss (and backward) of one sampled step over all layers; call right after
    `teacher.greedy_decode_capture`."""
    T = capture.n_queries
    if T < 1:
        raise RuntimeError("no decode queries were captured")
    P = int(prompt_len)
    n_layers = capture.n_layers
    weight = 1.0 / (T * n_layers)
    acc = {"loss": 0.0, "kl": 0.0}
    per_layer = []
    t_acc = {"routed_share": 0.0}
    n_routed = int(routed.sum())
    for layer in range(n_layers):
        q = capture.queries(layer)                                  # [Hq, T, D]
        key = cache.layers[layer].keys[0]                           # [Hkv, L, D]
        tr = teacher_rows(q, key, P, routed, capture.scaling, block_elems=block_elems)
        tops = teacher_topk(tr.p_bar, routed, budgets) if budgets else None
        t_acc["routed_share"] += float(tr.routed_share.mean()) / n_layers
        q_flat = q.transpose(0, 1).reshape(T, -1)                   # [T, Hq*D]
        res = indexer_layer_loss(indexer, q_flat, key, P, routed, tr.p_bar, weight,
                                 backward=backward, budgets=budgets, teacher_top=tops,
                                 key_block=key_block, block_elems=block_elems)
        acc["loss"] += res.loss
        acc["kl"] += res.kl_mean / n_layers
        per_layer.append(res.kl_mean)
        for k, v in res.metrics.items():
            acc[k] = acc.get(k, 0.0) + v / (T * n_layers)
        del q, tr, tops, q_flat
    return SampleResult(n_queries=T, prompt_len=P, n_routed=n_routed, metrics=acc,
                        teacher=t_acc, per_layer_kl=per_layer)

