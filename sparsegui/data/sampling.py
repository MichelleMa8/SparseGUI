"""Dataset splits, length-bucketed step sampling, and trajectory walks.

`walk` replays a trajectory with the prefix cache (prefill once, then extend per step),
which training, evaluation and calibration all use.
"""

from __future__ import annotations

import hashlib
import json
import queue
import random
import threading
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from .procua import CTX_BINS, ctx_bin

TRAIN_SET = "train_indexer"
SPLIT_FRACTIONS = (("train", 0.80), ("val", 0.05), ("test", 0.15))
EVAL_K = 6                           # evaluation steps per val / test trajectory
EVAL_K_OVER_40_STEPS = 8             # ... for trajectories of more than 40 steps
TRAIN_TARGET = 5_000
TRAIN_MIN_CTX = 10_000
TRAIN_PER_TRAJ_PER_BIN = 2
# Steps never sampled: suspicious key names, or no Action sentence in the source.
SKIP_FLAGS = {"odd_keys", "fallback_action"}


# --------------------------------------------------------------------------- #
# splits
# --------------------------------------------------------------------------- #
def group_keys(recs: list[dict]) -> dict[str, str]:
    """traj id -> group key; one group per connected component of shared setup id / goal."""
    parent: dict[str, str] = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    for r in recs:
        node = "T:" + r["id"]
        find(node)
        if r.get("setup_id"):
            union(node, "S:" + r["setup_id"])
        goal = " ".join((r.get("instruction") or r.get("goal") or "").lower().split())
        if goal:
            union(node, "G:" + goal)
    members = defaultdict(list)
    for r in recs:
        members[find("T:" + r["id"])].append(r["id"])
    # Key = smallest member id: stable when other members come or go.
    key_of_root = {root: min(ids) for root, ids in members.items()}
    return {r["id"]: key_of_root[find("T:" + r["id"])] for r in recs}


def split_of(group_key: str, seed: int) -> str:
    h = int.from_bytes(hashlib.sha256(f"{seed}:{group_key}".encode()).digest()[:8], "big")
    u = h / 2 ** 64
    acc = 0.0
    for name, frac in SPLIT_FRACTIONS:
        acc += frac
        if u < acc:
            return name
    return SPLIT_FRACTIONS[-1][0]


def n_usable(steps: list[dict], cap: int) -> int:
    """Number of leading steps whose context is within ``cap``."""
    n = 0
    for s in steps:
        if s["ctx"] > cap:
            break
        n += 1
    return n


# --------------------------------------------------------------------------- #
# step sampling
# --------------------------------------------------------------------------- #
def _spread(items: list, q: int) -> list:
    """q items evenly spread over ``items`` (deterministic)."""
    m = len(items)
    if q >= m:
        return list(items)
    return [items[int((j + 0.5) * m / q)] for j in range(q)]


def eval_k(n_steps: int) -> int:
    """Number of evaluation steps sampled from a val / test trajectory of ``n_steps``."""
    return EVAL_K_OVER_40_STEPS if n_steps > 40 else EVAL_K


def eval_sample_steps(steps: list[dict], k: int) -> list[int]:
    """Up to k step indices spread over positions and over the length bins present.

    Step 0 (no history) and steps flagged in SKIP_FLAGS are not candidates. Every bin
    present gets at least one sample when k allows; the rest is allotted proportionally
    to the bins' step counts (largest remainder).
    """
    cands = [s for s in steps if s["t"] > 0 and not set(s["flags"]) & SKIP_FLAGS]
    by_bin: dict[str, list[int]] = defaultdict(list)
    for s in cands:
        b = ctx_bin(s["ctx"])
        if b is not None:
            by_bin[b].append(s["t"])
    total = sum(len(v) for v in by_bin.values())
    if total <= k:
        return sorted(t for v in by_bin.values() for t in v)
    bins = [b for b, *_ in CTX_BINS if by_bin.get(b)]
    alloc = {b: 0 for b in bins}
    if k >= len(bins):
        for b in bins:
            alloc[b] = 1
    rest = k - sum(alloc.values())
    if rest > 0:
        cap_left = {b: len(by_bin[b]) - alloc[b] for b in bins}
        share = {b: rest * cap_left[b] / max(1, sum(cap_left.values())) for b in bins}
        for b in bins:
            alloc[b] += min(cap_left[b], int(share[b]))
        left = k - sum(alloc.values())
        for b in sorted(bins, key=lambda b: -(share[b] - int(share[b]))):
            if left <= 0:
                break
            if alloc[b] < len(by_bin[b]):
                alloc[b] += 1
                left -= 1
    if k < len(bins):              # fewer slots than bins: spread over all candidates
        return sorted(_spread(sorted(t for v in by_bin.values() for t in v), k))
    return sorted(t for b in bins for t in _spread(by_bin[b], alloc[b]))


def train_samples(recs: list[dict], seed: int, target: int = TRAIN_TARGET) -> list[tuple[str, int]]:
    """~target (traj id, step) pairs, context in [TRAIN_MIN_CTX, cap], equal quota per bin."""
    rng = random.Random(seed)
    pools: dict[str, dict[str, list[int]]] = {b: defaultdict(list) for b, *_ in CTX_BINS}
    for r in recs:
        for s in r["steps"]:
            if s["t"] == 0 or s["ctx"] < TRAIN_MIN_CTX or set(s["flags"]) & SKIP_FLAGS:
                continue
            b = ctx_bin(s["ctx"])
            if b is not None:
                pools[b][r["id"]].append(s["t"])
    bins = [b for b, *_ in CTX_BINS]
    avail = {b: sum(min(len(v), TRAIN_PER_TRAJ_PER_BIN) for v in pools[b].values()) for b in bins}
    # Equal quota per bin, redistributing what a bin cannot supply.
    quota = {b: 0 for b in bins}
    left, open_bins = target, [b for b in bins if avail[b] > 0]
    while left > 0 and open_bins:
        each = max(1, left // len(open_bins))
        for b in list(open_bins):
            add = min(each, avail[b] - quota[b], left)
            quota[b] += add
            left -= add
            if quota[b] >= avail[b]:
                open_bins.remove(b)
            if left <= 0:
                break
    out = []
    for b in bins:
        trajs = sorted(pools[b])
        rng.shuffle(trajs)
        picked: dict[str, set] = defaultdict(set)
        n = 0
        for _round in range(TRAIN_PER_TRAJ_PER_BIN):
            for tid in trajs:
                if n >= quota[b]:
                    break
                free = [t for t in pools[b][tid] if t not in picked[tid]]
                if not free:
                    continue
                t = rng.choice(free)
                picked[tid].add(t)
                out.append((tid, t))
                n += 1
    return out


# --------------------------------------------------------------------------- #
# trajectory jobs
# --------------------------------------------------------------------------- #
@dataclass
class TrajectoryJob:
    traj_id: str
    steps: dict[int, dict]              # sampled step -> sample row (ctx, bin, ...)
    record: dict | None = None          # trajectories.jsonl record, loaded lazily

    @property
    def last_step(self) -> int:
        return max(self.steps)

    @property
    def max_ctx(self) -> int:
        return max(int(r["ctx"]) for r in self.steps.values())

    @property
    def n_samples(self) -> int:
        return len(self.steps)

    def cost(self, sample_tokens: int = 10_000) -> float:
        """Rough GPU cost in prefill-token equivalents: the walk prefills ~max_ctx
        tokens, and each sampled step adds a greedy reply plus the per-layer loss."""
        return self.max_ctx + sample_tokens * self.n_samples


def load_jobs(samples: str | Path, sets=(TRAIN_SET,), ctx_cap: int | None = None,
              traj_ids=None) -> list[TrajectoryJob]:
    """Sampled steps of ``samples.jsonl`` grouped by trajectory (sorted by id)."""
    want = set(sets)
    ids = set(traj_ids) if traj_ids else None
    by = defaultdict(dict)
    with open(samples, encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if r["set"] not in want or (ids is not None and r["traj_id"] not in ids):
                continue
            if ctx_cap and int(r["ctx"]) > ctx_cap:
                continue
            by[r["traj_id"]][int(r["step"])] = r
    return [TrajectoryJob(t, dict(sorted(s.items()))) for t, s in sorted(by.items())]


def attach_records(jobs: list[TrajectoryJob], path: str | Path) -> None:
    """Fill ``job.record`` from ``trajectories.jsonl`` (streams the file once)."""
    need = {j.traj_id: j for j in jobs if j.record is None}
    if not need:
        return
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line)
            j = need.get(rec["id"])
            if j is not None:
                j.record = rec
    missing = [t for t, j in need.items() if j.record is None]
    if missing:
        raise KeyError(f"{len(missing)} trajectories not in {path}, e.g. {missing[:3]}")


def bucketed_order(traj_ids: list[str], n_buckets: int, seed: int) -> tuple[list[int], list[int]]:
    """Shuffle trajectories into ``n_buckets`` equal groups; returns (order, bucket ends)."""
    rng = random.Random(seed)
    trajs = sorted(set(traj_ids))
    rng.shuffle(trajs)
    bucket_of = {t: (k * n_buckets) // len(trajs) for k, t in enumerate(trajs)}
    groups: list[list[int]] = [[] for _ in range(n_buckets)]
    for i, t in enumerate(traj_ids):
        groups[bucket_of[t]].append(i)
    order, ends = [], []
    for g in groups:
        rng.shuffle(g)
        order.extend(g)
        ends.append(len(order))
    return order, ends


def round_schedule(jobs: list[TrajectoryJob], world: int, n_buckets: int, seed: int):
    """Split trajectories into rounds of ``world`` (one per rank, similar cost), grouped in
    buckets; returns ``(rounds, bucket_ends)``."""
    order, ends = bucketed_order([j.traj_id for j in jobs], n_buckets, seed)
    rounds, bucket_ends, start = [], [], 0
    for k, end in enumerate(ends):
        idx = sorted(order[start:end], key=lambda i: (-jobs[i].cost(), jobs[i].traj_id))
        chunk = [idx[a:a + world] for a in range(0, len(idx), world)]
        random.Random(seed * 1000 + k).shuffle(chunk)
        rounds.extend(chunk)
        bucket_ends.append(len(rounds))
        start = end
    return rounds, bucket_ends


# --------------------------------------------------------------------------- #
# the walk
# --------------------------------------------------------------------------- #
def _prefetch(gen, depth: int = 2):
    """Run a generator on a background thread, ``depth`` items ahead."""
    q: queue.Queue = queue.Queue(maxsize=depth)
    stop = threading.Event()
    sentinel = object()

    def put(item) -> bool:
        # never block forever: the consumer may have stopped reading
        while not stop.is_set():
            try:
                q.put(item, timeout=0.5)
                return True
            except queue.Full:
                continue
        return False

    def work():
        try:
            for item in gen:
                if not put(item):
                    return
            put(sentinel)
        except BaseException as exc:            # surface builder errors in the consumer
            put(exc)

    th = threading.Thread(target=work, daemon=True)
    th.start()
    try:
        while True:
            item = q.get()
            if item is sentinel:
                return
            if isinstance(item, BaseException):
                raise item
            yield item
    finally:
        stop.set()
        th.join()       # the builder's caches must not be shared with the next walk


@dataclass
class WalkStats:
    n_prefilled_steps: int = 0
    prefill_ms: float = 0.0
    wait_s: float = 0.0                 # time the GPU loop waited for the builder
    timings: list = field(default_factory=list)


def step_inputs(inputs: dict, inc, device, dtype) -> dict:
    """Device inputs of one walk step: the full prompt at the first step, else the full
    ids with only the new screenshot's pixels."""
    from sparsegui.utils import to_device

    if inc is None:
        return to_device(inputs, device, dtype)
    gpu = to_device({k: inputs[k] for k in ("input_ids", "mm_token_type_ids", "image_grid_thw")},
                    device, dtype)
    gpu["pixel_values"] = inc.pixel_values.to(device, dtype)
    return gpu


def walk(decoder, cache, builder, traj, last_step: int, sampled, device, dtype,
         stats: WalkStats | None = None, prefetch: bool = True):
    """Yield ``(step, inputs)`` at every sampled step, with the prefix cache filled.

    ``decoder`` is a `SharedPrefixDecoder`; after each yield the caller may decode (the
    cache is rewound by the next ``extend``). ``inputs`` are the CPU model inputs of the
    step (``input_ids`` etc.).
    """
    sampled = set(int(s) for s in sampled)
    stats = stats if stats is not None else WalkStats()
    gen = builder.iter_full_history(traj, steps=range(last_step + 1))
    it = _prefetch(gen) if prefetch else gen
    t_wait = time.perf_counter()
    for t, inputs, inc in it:
        stats.wait_s += time.perf_counter() - t_wait
        if inc is None:
            ms = decoder.prefill(step_inputs(inputs, None, device, dtype), cache=cache)
        else:
            ms = decoder.extend(step_inputs(inputs, inc, device, dtype), inc.prev_len,
                                start=inc.start)
        stats.n_prefilled_steps += 1
        stats.prefill_ms += ms
        stats.timings.append((t, int(inputs["input_ids"].shape[1]), ms))
        if t in sampled:
            yield t, inputs
        t_wait = time.perf_counter()
