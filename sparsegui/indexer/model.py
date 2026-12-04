"""The learned token Indexer and its checkpoint I/O.

    r_{t,s} = (W_q q_t)^T (W_k k_s) / sqrt(d_r)

``q_t`` / ``k_s`` are the post-RoPE query and key of the attention layer; one
(W_q, W_k) pair is shared by all layers.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import torch
import torch.nn as nn

from sparsegui.hub import DEFAULT_INDEXER

CHECKPOINT_FORMAT = "sparsegui.indexer.v1"      # .pt files of scripts/train_indexer.py
RELEASE_ARCHITECTURE = "SparseGUIIndexer"       # config.json of released folders (the Hub)


@dataclass(frozen=True)
class IndexerConfig:
    n_layers: int = 36
    n_q_heads: int = 32
    n_kv_heads: int = 8
    head_dim: int = 128
    index_dim: int = 128          # d_r

    @property
    def q_dim(self) -> int:
        return self.n_q_heads * self.head_dim

    @property
    def k_dim(self) -> int:
        return self.n_kv_heads * self.head_dim

    @classmethod
    def from_model_config(cls, config, **overrides) -> "IndexerConfig":
        text = getattr(config, "text_config", config)
        head_dim = getattr(text, "head_dim", None) or text.hidden_size // text.num_attention_heads
        return cls(n_layers=text.num_hidden_layers, n_q_heads=text.num_attention_heads,
                   n_kv_heads=text.num_key_value_heads, head_dim=head_dim, **overrides)

    @classmethod
    def from_dict(cls, d: dict) -> "IndexerConfig":
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})

    def as_dict(self) -> dict:
        return asdict(self)


class Indexer(nn.Module):
    """Two bias-free projections shared by all layers: ``W_q`` [d_r, Hq*D], ``W_k`` [d_r, Hkv*D]."""

    def __init__(self, cfg: IndexerConfig):
        super().__init__()
        self.cfg = cfg
        self.w_q = nn.Linear(cfg.q_dim, cfg.index_dim, bias=False)
        self.w_k = nn.Linear(cfg.k_dim, cfg.index_dim, bias=False)
        self.always_on: dict | None = None    # resident set stored with a released checkpoint

    def keys(self, k_post: torch.Tensor) -> torch.Tensor:
        """Indexer keys ``W_k k`` [L, d_r] of flattened post-RoPE keys [L, Hkv*D]."""
        return self.w_k(k_post.float())

    def forward(self, q_post: torch.Tensor, k_post: torch.Tensor) -> torch.Tensor:
        """Scores r [T, L] of queries [T, Hq*D] over keys [L, Hkv*D] (float32)."""
        qt = self.w_q(q_post.float())
        return qt @ self.keys(k_post).T / math.sqrt(self.cfg.index_dim)

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


# --------------------------------------------------------------------------- #
# checkpoints
# --------------------------------------------------------------------------- #
def save_indexer(path: str | Path, indexer: Indexer, **extra) -> None:
    """Write ``indexer`` (plus ``extra`` entries, e.g. optimizer state) atomically."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": CHECKPOINT_FORMAT,
        "config": indexer.cfg.as_dict(),
        "state_dict": {k: v.detach().cpu() for k, v in indexer.state_dict().items()},
        "n_params": indexer.n_params(),
        **extra,
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def read_checkpoint(path: str | Path) -> tuple[IndexerConfig, dict, dict]:
    """``(config, state_dict, payload)`` of an Indexer checkpoint: a ``.pt`` file written
    by `save_indexer`, or a released folder (``config.json`` + ``model.safetensors``)."""
    path = Path(path)
    if path.is_dir():
        from safetensors.torch import load_file

        meta = json.loads((path / "config.json").read_text())
        if meta.get("architecture") != RELEASE_ARCHITECTURE:
            raise ValueError(f"{path}: not an Indexer checkpoint folder "
                             f"(architecture {meta.get('architecture')!r})")
        return (IndexerConfig.from_dict(meta), load_file(str(path / "model.safetensors")),
                meta)
    payload = torch.load(path, map_location="cpu", weights_only=False)
    fmt = payload.get("format")
    if fmt == CHECKPOINT_FORMAT:
        return IndexerConfig.from_dict(payload["config"]), payload["state_dict"], payload
    raise ValueError(f"{path}: not an Indexer checkpoint (format {fmt!r})")


def load_indexer(spec: str | Path = DEFAULT_INDEXER, device="cpu",
                 revision: str | None = None) -> Indexer:
    """The Indexer of a checkpoint, in eval mode on ``device``.

    ``spec``: a Hub id (default ``M-Ma/SparseGUI-Indexer/evocua-8b-20260105``, downloaded
    on first use), a local released folder or a ``.pt`` file from ``scripts/train_indexer.py``.
    A released checkpoint also carries its resident set (``indexer.always_on``, see
    `indexer.resident.resolve_resident`).
    """
    from sparsegui.hub import resolve_indexer

    cfg, sd, meta = read_checkpoint(resolve_indexer(spec, revision=revision))
    ix = Indexer(cfg)
    ix.load_state_dict(sd)
    ix.always_on = meta.get("always_on")
    return ix.to(device).eval()
