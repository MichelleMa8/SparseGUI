"""The resident set: prompt positions every decoding query keeps, outside the budget.

Attention sinks near the start plus a local window at the end of the prompt, calibrated
from the backbone's dense attention (`calibrate`).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

# Thresholds are in units of attention mass (layer-mean head-mean attention). A uniform
# distribution over a 10k context gives 1e-4 per token, over 160k about 6e-6.
SINK_PRESENCE_FRACTION = 0.95   # "nearly every sample": content independence
LOCAL_MEAN_THRESHOLD = 0.01     # mean share that pulls a tail offset into the window
DRAIN_RATIO = 0.5               # ||v_p|| / layer-median ||v|| at or below this = value drained
SLOT_FLOOR = 1.1e-4             # share of the marginal routed token

CAL_HEAD = 32                   # absolute positions 0..31 examined for sinks
CAL_TAIL = 64                   # tail offsets 0..63 (0 = the query) examined for the window

# the calibrated resident set of EvoCUA-8B (also stored in the released checkpoint)
DEFAULT_RESIDENT = Path(__file__).resolve().parents[2] / "configs" / "resident_evocua_8b.json"


@dataclass
class ResidentSpec:
    head_positions: list[int] = field(default_factory=list)
    tail_window: int = 0
    backbone: str | None = None
    criteria: dict = field(default_factory=dict)
    evidence: dict = field(default_factory=dict)

    @property
    def size(self) -> int:
        return len(self.head_positions) + self.tail_window

    def mask(self, length: int) -> np.ndarray:
        """Boolean [length]: True at the resident positions of a ``length``-token prompt."""
        return self.head_mask(length) | self.tail_mask(length)

    def head_mask(self, length: int) -> np.ndarray:
        m = np.zeros(length, dtype=bool)
        for p in self.head_positions:
            if 0 <= p < length:
                m[p] = True
        return m

    def tail_mask(self, length: int) -> np.ndarray:
        m = np.zeros(length, dtype=bool)
        if self.tail_window > 0:
            m[max(0, length - self.tail_window):] = True
        return m

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2) + "\n")

    @classmethod
    def load(cls, path: str | Path) -> "ResidentSpec":
        return cls(**json.loads(Path(path).read_text()))


def resolve_resident(path: str | Path | None = None, indexer=None) -> ResidentSpec:
    """The resident set to decode with: ``path`` if given, else the one stored with the
    Indexer checkpoint (``always_on`` of a released folder), else `DEFAULT_RESIDENT`."""
    if path is not None:
        return ResidentSpec.load(path)
    ao = getattr(indexer, "always_on", None)
    if ao:
        return ResidentSpec(head_positions=[int(p) for p in ao["head_positions"]],
                            tail_window=int(ao["tail_window"]))
    return ResidentSpec.load(DEFAULT_RESIDENT)


def calibrate(
    head_attn: np.ndarray,
    tail_attn: np.ndarray,
    *,
    head_vnorm: np.ndarray,
    vnorm_median: np.ndarray,
    sink_fraction: float = SINK_PRESENCE_FRACTION,
    local_mean: float = LOCAL_MEAN_THRESHOLD,
    drain_ratio: float = DRAIN_RATIO,
    slot_floor: float = SLOT_FLOOR,
    backbone: str | None = None,
) -> ResidentSpec:
    """Decide the resident set (sinks + window) from per-sample, per-layer attention and
    value-norm statistics.

    A head position is a sink in a layer when it is content-independent (it gets more
    than ``slot_floor`` in nearly every sample), value-drained (its value norm is at most
    ``drain_ratio`` of the layer median) and worth a slot (mean share above
    ``slot_floor``); the sinks are the union over layers."""
    head = np.asarray(head_attn, dtype=np.float64)
    tail = np.asarray(tail_attn, dtype=np.float64)
    if head.ndim == 2:
        head, tail = head[:, None, :], tail[:, None, :]

    head_mean = head.mean(axis=0)                              # [layers, K]
    vn = np.asarray(head_vnorm, dtype=np.float64)
    med = np.asarray(vnorm_median, dtype=np.float64)
    if vn.ndim == 2:
        vn, med = vn[:, None, :], med[:, None]
    ratio = np.median(vn / np.maximum(med[:, :, None], 1e-12), axis=0)   # [layers, K]
    head_presence = (head > slot_floor).mean(axis=0)
    is_sink = ((ratio <= drain_ratio) & (head_mean > slot_floor)
               & (head_presence >= sink_fraction))
    heads = sorted({int(p) for p in np.nonzero(is_sink)[1]})
    sink_layers = {str(p): [int(l) for l in np.flatnonzero(is_sink[:, p])] for p in heads}

    tail_mean = tail.mean(axis=0)                              # [layers, W]
    loud = tail_mean >= local_mean
    per_layer_window = [int(np.flatnonzero(r).max()) + 1 if r.any() else 0 for r in loud]
    window = max(per_layer_window) if per_layer_window else 0

    # masses are reported layer-mean, per sample, then averaged over samples
    sink_mass = head[:, :, heads].sum(axis=2).mean(axis=1) if heads else np.zeros(len(head))
    local_mass = tail[:, :, :window].sum(axis=2).mean(axis=1) if window else np.zeros(len(tail))
    return ResidentSpec(
        head_positions=heads,
        tail_window=window,
        backbone=backbone,
        criteria={"rule": "mechanistic (content-independent + value-drained + worth a slot), "
                          "per layer, union over layers",
                  "drain_ratio": drain_ratio, "slot_floor": slot_floor,
                  "sink_fraction": sink_fraction, "local_mean": local_mean,
                  "n_samples": int(head.shape[0]), "n_layers": int(head.shape[1])},
        evidence={
            "sink_layers": sink_layers,
            # over the layers where the position qualified: median and the worst (highest)
            "sink_vnorm_ratio": {str(p): {"median": round(float(np.median(ratio[is_sink[:, p], p])), 3),
                                          "max": round(float(ratio[is_sink[:, p], p].max()), 3)}
                                 for p in heads},
            "sink_peak_mean": {str(p): round(float(head_mean[:, p].max()), 4) for p in heads},
            "tail_window_per_layer": per_layer_window,
            "head_mean_layer_avg": [round(float(x), 6) for x in head_mean.mean(axis=0)],
            "tail_mean_layer_avg": [round(float(x), 6) for x in tail_mean.mean(axis=0)],
            "sink_mass_mean": float(sink_mass.mean()),
            "local_mass_mean": float(local_mass.mean()),
        },
    )


def decide_from_dump(dump: str | Path, *, backbone: str | None = None,
                     drain_ratio: float = DRAIN_RATIO,
                     local_mean: float = LOCAL_MEAN_THRESHOLD) -> ResidentSpec:
    """Apply `calibrate` to a parquet dump written by ``scripts/calibrate_resident.py``."""
    import pyarrow.parquet as pq

    t = pq.read_table(dump, columns=["head_attn", "tail_attn", "head_vnorm", "vnorm_median"])
    cols = t.to_pydict()
    head = np.stack([np.stack(x) for x in cols["head_attn"]])      # [n, layers, K]
    tail = np.stack([np.stack(x) for x in cols["tail_attn"]])
    vnorm = np.stack([np.stack(x) for x in cols["head_vnorm"]])
    vmed = np.stack([np.asarray(x) for x in cols["vnorm_median"]])
    return calibrate(head, tail, head_vnorm=vnorm, vnorm_median=vmed,
                     drain_ratio=drain_ratio, local_mean=local_mean, backbone=backbone)


def sample_statistics(capture, cache, prompt_len: int) -> dict:
    """Calibration statistics of one prompt, after ``greedy_decode_capture(..., 1)``.

    The action query (the last prompt token) attends over the whole prompt; per layer,
    its head-mean attention and the mean-over-KV-heads value norms are read at the
    first ``CAL_HEAD`` positions and the last ``CAL_TAIL`` offsets.
    """
    import torch

    from .teacher import teacher_rows

    P = int(prompt_len)
    dev = cache.layers[0].keys.device
    routed = torch.ones(P, dtype=torch.bool, device=dev)
    head, tail, hv, tv, med = [], [], [], [], []
    for layer in range(capture.n_layers):
        tr = teacher_rows(capture.queries(layer), cache.layers[layer].keys[0], P, routed,
                          capture.scaling, keep_prompt=True)
        a = tr.p_prompt[0]                                               # [P]
        vn = cache.layers[layer].values[0, :, :P].float().norm(dim=-1).mean(0)
        head.append(a[:CAL_HEAD].cpu().numpy())
        tail.append(a.flip(0)[:CAL_TAIL].cpu().numpy())                 # offset 0 = query
        hv.append(vn[:CAL_HEAD].cpu().numpy())
        tv.append(vn.flip(0)[:CAL_TAIL].cpu().numpy())
        med.append(float(vn.median()))
    return {"head_attn": np.stack(head).tolist(), "tail_attn": np.stack(tail).tolist(),
            "head_vnorm": np.stack(hv).tolist(), "tail_vnorm": np.stack(tv).tolist(),
            "vnorm_median": med}
