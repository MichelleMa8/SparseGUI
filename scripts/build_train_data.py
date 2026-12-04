#!/usr/bin/env python
"""Build the ProCUA-SFT dataset used to train and evaluate the Indexer.

Converts every trajectory to EvoCUA tool calls, splits by trajectory, counts the
full-history context of each step and samples the training / evaluation steps. Writes
``trajectories.jsonl``, ``samples.jsonl`` and ``summary.json`` to ``--output-dir``.

    python scripts/build_train_data.py --procua-dir /path/to/ProCUA-SFT \\
        --output-dir data/procua --workers 32
"""
from __future__ import annotations

import argparse
import json
import os
import time
from collections import Counter
from functools import partial
from multiprocessing import Pool
from pathlib import Path

from sparsegui.data import procua as P
from sparsegui.data import sampling as S

_TOK = None


def _tokenizer(model: str):
    global _TOK
    if _TOK is None:
        from transformers import AutoTokenizer
        _TOK = AutoTokenizer.from_pretrained(model)
    return _TOK


def _image_size(path: Path) -> tuple[int, int]:
    from PIL import Image
    with Image.open(path) as im:
        return im.size


# --------------------------------------------------------------------------- #
# stage 1: convert
# --------------------------------------------------------------------------- #
def _step_record(s: P.ConvertedStep, ctx: int) -> dict:
    return {"t": s.index, "screenshot": s.screenshot, "action": s.action,
            "tool_calls": s.tool_calls, "reply": s.reply, "action_type": s.action_type,
            "code": s.source_code, "ctx": ctx, "flags": s.flags}


def convert_one(traj_dir: str, root: str, model: str) -> dict:
    try:
        rec = _convert_one_unsafe(traj_dir, Path(root), model)
        json.dumps(rec, ensure_ascii=False).encode("utf-8")      # must be writable
        return rec
    except Exception as exc:  # noqa: BLE001 - one bad trajectory must not stop the build
        return {"id": P.procua_traj_id(traj_dir, root), "dropped": "error",
                "detail": f"{type(exc).__name__}: {str(exc)[:200]}", "stats": {}}


def _convert_one_unsafe(traj_dir: str, root: Path, model: str) -> dict:
    stats: dict = {}
    tid = P.procua_traj_id(traj_dir, root)
    try:
        tr = P.load_procua_trajectory(traj_dir, root, stats)
    except P.TrajectoryDropped as exc:
        meta = {}
        try:
            d = json.loads((Path(traj_dir) / "trajectory.json").read_text())
            setup = (d.get("metadata") or {}).get("osworld_setup") or {}
            meta = {"setup_id": setup.get("id"), "goal": (d.get("goal") or "").strip()}
        except (OSError, ValueError):
            pass
        return {"id": tid, "dropped": exc.reason, "detail": exc.detail, "stats": stats, **meta}

    # Screen size: metadata vs the real PNG (the visual-token count depends on it).
    img_w, img_h = _image_size(root / tr.steps[0].screenshot)
    if (img_w, img_h) != (tr.width, tr.height):
        stats["image_size_mismatch"] = 1

    ctx = P.full_history_context_lengths(
        _tokenizer(model), tr.instruction, [s.reply for s in tr.steps],
        [(img_w, img_h)] * len(tr.steps))
    return {
        "id": tid, "source": "procua", "instruction": tr.instruction, "terminal": tr.terminal,
        "width": tr.width, "height": tr.height, "image_size": [img_w, img_h], **tr.meta,
        "n_steps_total": len(tr.steps),
        "steps": [_step_record(s, c) for s, c in zip(tr.steps, ctx)],
        "stats": stats,
    }


def convert_all(root: Path, model: str, cache: Path, workers: int) -> None:
    dirs = [str(d) for d in P.iter_procua_dirs(root)]
    print(f"[convert] {len(dirs)} trajectory dirs under {root}, workers={workers}", flush=True)
    t0 = time.time()
    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_suffix(".tmp")
    n = 0
    fn = partial(convert_one, root=str(root), model=model)
    with Pool(workers) as pool, open(tmp, "w", encoding="utf-8") as fh:
        for rec in pool.imap(fn, dirs, chunksize=16):
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n += 1
            if n % 1000 == 0:
                print(f"[convert] {n}/{len(dirs)} {time.time() - t0:.0f}s", flush=True)
    tmp.replace(cache)
    print(f"[convert] done in {time.time() - t0:.0f}s -> {cache}", flush=True)


# --------------------------------------------------------------------------- #
# stage 2: assemble
# --------------------------------------------------------------------------- #
def assemble(recs: list[dict], out: Path, *, cap: int, seed: int,
             extra_summary: dict) -> dict:
    """Split, truncate, sample and write the dataset files; returns the summary."""
    out.mkdir(parents=True, exist_ok=True)
    groups = S.group_keys(recs)
    traj_lines, by_id = [], {}
    for r in recs:
        split = S.split_of(groups[r["id"]], seed)
        n = S.n_usable(r["steps"], cap)
        if n == 0:
            continue
        rec = {
            "id": r["id"], "source": "procua", "split": split, "group": groups[r["id"]],
            "instruction": r["instruction"], "terminal": r["terminal"],
            "width": r["width"], "height": r["height"],
            "n_steps_total": r["n_steps_total"], "n_steps": n, "truncated": n < r["n_steps_total"],
            "meta": {k: r.get(k) for k in ("setup_id", "snapshot", "data_source") if k in r},
            "steps": r["steps"][:n],
        }
        traj_lines.append(rec)
        by_id[rec["id"]] = rec

    samples = []
    for rec in traj_lines:
        if rec["split"] in ("val", "test") and rec["terminal"] == "success":
            for t in S.eval_sample_steps(rec["steps"], S.eval_k(rec["n_steps_total"])):
                s = rec["steps"][t]
                samples.append({"traj_id": rec["id"], "step": t, "ctx": s["ctx"],
                                "bin": P.ctx_bin(s["ctx"]), "set": rec["split"]})
    train = [r for r in traj_lines if r["split"] == "train"]
    for tid, t in sorted(S.train_samples(train, seed)):
        s = by_id[tid]["steps"][t]
        samples.append({"traj_id": tid, "step": t, "ctx": s["ctx"],
                        "bin": P.ctx_bin(s["ctx"]), "set": S.TRAIN_SET})

    with open(out / "trajectories.jsonl", "w", encoding="utf-8") as fh:
        for rec in traj_lines:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    with open(out / "samples.jsonl", "w", encoding="utf-8") as fh:
        for s in samples:
            fh.write(json.dumps(s) + "\n")

    def count(rs, key):
        return dict(sorted(Counter(key(r) for r in rs).items()))

    summary = {
        **extra_summary,
        "ctx_cap": cap, "seed": seed, "bins": P.CTX_BINS, "split_fractions": S.SPLIT_FRACTIONS,
        "n_groups": len({groups[r["id"]] for r in traj_lines}),
        "trajectories": {sp: {
            "n": sum(r["split"] == sp for r in traj_lines),
            "steps_usable": sum(r["n_steps"] for r in traj_lines if r["split"] == sp),
            "terminal": count([r for r in traj_lines if r["split"] == sp], lambda r: r["terminal"]),
            "truncated": sum(r["truncated"] for r in traj_lines if r["split"] == sp),
        } for sp in sorted({r["split"] for r in traj_lines})},
        "samples": {st: {"n": sum(s["set"] == st for s in samples),
                         "trajectories": len({s["traj_id"] for s in samples if s["set"] == st}),
                         "by_bin": count([s for s in samples if s["set"] == st], lambda s: s["bin"])}
                    for st in sorted({s["set"] for s in samples})},
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--procua-dir", type=Path, required=True, help="root of nvidia/ProCUA-SFT")
    ap.add_argument("--model", default="meituan/EvoCUA-8B-20260105",
                    help="tokenizer used to count context tokens")
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--ctx-cap", type=int, default=P.CTX_CAP)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 8)
    ap.add_argument("--reconvert", action="store_true", help="redo stage 1")
    args = ap.parse_args()

    cache = args.output_dir / "_cache" / "procua_converted.jsonl"
    if args.reconvert or not cache.exists():
        convert_all(args.procua_dir, args.model, cache, args.workers)
    else:
        print(f"[convert] reusing {cache}", flush=True)

    recs, dropped = [], []
    conv_stats = Counter()
    with open(cache, encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            conv_stats.update(r.pop("stats", {}))
            if "dropped" in r:
                dropped.append(r)
                continue
            recs.append(r)
    conversion = {
        "trajectory_dirs": len(recs) + len(dropped), "converted": len(recs),
        "dropped": dict(Counter(r["dropped"] for r in dropped).most_common()),
        "steps_converted": sum(len(r["steps"]) for r in recs),
        "counters": dict(sorted(conv_stats.items())),
        "tool_call_actions": dict(Counter(tc["action"] for r in recs for s in r["steps"]
                                          for tc in s["tool_calls"]).most_common()),
        "terminal": dict(Counter(r["terminal"] for r in recs)),
    }
    print(f"[assemble] {len(recs)} converted, {len(dropped)} dropped", flush=True)
    summary = assemble(recs, args.output_dir, cap=args.ctx_cap, seed=args.seed,
                       extra_summary={"conversion": conversion})
    print(json.dumps({k: v for k, v in summary.items() if k != "conversion"},
                     indent=1))


if __name__ == "__main__":
    main()
