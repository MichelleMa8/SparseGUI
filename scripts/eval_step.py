#!/usr/bin/env python
"""Step-level action accuracy of EvoCUA with dense vs Indexer-sparse decoding.

``run`` decodes every sampled step in both modes on the same cached prompt and scores
the replies; ``report`` summarises the results.

Two datasets:

* ``--dataset gui-longdep`` (default): the GUI-LongDep benchmark (``M-Ma/GUI-LongDep``,
  downloaded on first use). Each reply is scored with the benchmark's own ``score.py``
  (``strict``) and also matched against the gold action (``match``).
* ``--dataset procua``: sampled steps of the ProCUA-SFT test split built by
  ``scripts/build_train_data.py`` (``match`` only).

    # GUI-LongDep with the released Indexer (both downloaded from the Hub)
    python scripts/eval_step.py run --output-dir outputs/gui_longdep
    # ProCUA-SFT test split with your own checkpoint
    python scripts/eval_step.py run --dataset procua --samples data/procua/samples.jsonl \\
        --set test --trajectories data/procua/trajectories.jsonl \\
        --image-root /path/to/ProCUA-SFT --indexer runs/indexer/indexer.pt \\
        --output-dir outputs/procua_step
    python scripts/eval_step.py report outputs/gui_longdep
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch

from sparsegui import DEFAULT_BUDGET
from sparsegui.agent import actions as am
from sparsegui.hub import DEFAULT_INDEXER, GUI_LONGDEP_REPO

MODES = ("dense", "sparse")


def read_jsonl(path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def boot_ci(pairs: dict[str, list[float]], n: int, seed: int = 0) -> tuple[float, float, float]:
    """Mean of per-sample differences with a trajectory-bootstrap 95% CI."""
    tids = sorted(pairs)
    flat = [d for t in tids for d in pairs[t]]
    mean = sum(flat) / len(flat)
    rng, stats = random.Random(seed), []
    for _ in range(n):
        xs = [d for t in (rng.choice(tids) for _ in tids) for d in pairs[t]]
        stats.append(sum(xs) / len(xs))
    stats.sort()
    return mean, stats[int(0.025 * n)], stats[int(0.975 * n) - 1]


def score_reply(text: str, sample: dict, gold_calls: list[dict], tol: float, bench) -> dict:
    """``match`` against the gold tool calls; with GUI-LongDep also its ``strict`` score."""
    try:
        parsed = am.parse_evocua_reply(text)
        calls, err = parsed.calls, None
    except Exception as e:  # noqa: BLE001 - recorded, scored as no call
        calls, err = [], f"{type(e).__name__}: {e}"
    m = am.match_step(gold_calls, calls, tol)
    row = {"raw": text, "pred_calls": calls, "parse_error": err, "match": m.first,
           "match_all": m.all, "match_info": m.to_json()}
    if bench is not None:
        sc = bench.score(sample, text)
        row.update(sample_id=sample["sample_id"], strict=float(sc["correct"]),
                   strict_action=float(sc["action"]), strict_reasons=sc["reasons"])
    return row


def load_procua(args):
    """(samples, records) of the ProCUA-SFT build (``scripts/build_train_data.py``)."""
    samples = [s for s in read_jsonl(args.samples)
               if args.set is None or s.get("set", args.set) == args.set]
    wanted = {s["traj_id"] for s in samples}
    records = {}
    for path in args.trajectories:
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            if r["id"] in wanted:
                records[r["id"]] = r
    return samples, records


# --------------------------------------------------------------------------- #
def run(args) -> int:
    from sparsegui.agent.model import load_model
    from sparsegui.agent.prompt import EvoCUASequenceBuilder
    from sparsegui.data.procua import to_evocua_trajectory
    from sparsegui.data.sampling import WalkStats, walk
    from sparsegui.engine import Engine
    from sparsegui.indexer import load_indexer, resolve_resident
    from sparsegui.utils import GiB

    modes = [m for m in args.modes.split(",") if m]
    if not set(modes) <= set(MODES):
        raise SystemExit(f"--modes must be among {MODES}")
    if args.kv_offload and modes != ["sparse"]:
        raise SystemExit("--kv-offload decodes sparsely only (--modes sparse)")
    bench = None
    if args.dataset == "gui-longdep":
        from sparsegui.data.gui_longdep import load_gui_longdep

        bench = load_gui_longdep(args.gui_longdep)
        samples, records, image_root = bench.samples, bench.records, bench.root
    else:
        samples, records = load_procua(args)
        image_root = args.image_root
    by_traj: dict[str, dict[int, dict]] = defaultdict(dict)
    for s in samples:
        by_traj[s["traj_id"]][int(s["step"])] = s
    missing = sorted(set(by_traj) - set(records))
    if missing:
        raise SystemExit(f"{len(missing)} trajectories not found, e.g. {missing[:3]}")
    si, sn = (int(x) for x in args.shard.split("/"))
    order = sorted(by_traj, key=lambda t: (-max(s.get("ctx", 0) for s in by_traj[t].values()), t))
    mine = order[si::sn]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.output_dir / f"rows_shard{si}of{sn}.jsonl"
    done = set()
    if out_path.exists():
        done = {(r["traj_id"], r["step"], r["mode"]) for r in read_jsonl(out_path)
                if r.get("kind") == "sample" and "error" not in r}

    model, proc = load_model(args.model, attn_implementation=args.prefill_attn,
                             device_map={"": args.device})
    indexer = resident = None
    if "sparse" in modes:
        indexer = load_indexer(args.indexer, device=model.device)
        resident = resolve_resident(args.resident, indexer)
    capacity = args.max_ctx + args.max_new_tokens + 8
    engine = Engine(model, attn=modes[0], indexer=indexer, resident=resident, capacity=capacity,
                    max_new_tokens=args.max_new_tokens, budget=args.budget,
                    backend=args.decode_backend, buckets=args.buckets, offload=args.kv_offload,
                    offload_cand=args.offload_cand, offload_ws_rows=args.offload_ws_rows,
                    offload_host_capacity=args.offload_host_capacity)
    builder = EvoCUASequenceBuilder(proc)
    tok = proc.tokenizer
    with open(args.output_dir / "runs.jsonl", "a") as fh:
        fh.write(json.dumps(dict(shard=f"{si}/{sn}", modes=modes, budget=args.budget,
                                 capacity=capacity, n_traj=len(mine),
                                 indexer=str(args.indexer)), default=str) + "\n")

    with open(out_path, "a", encoding="utf-8") as fh:
        for k, tid in enumerate(mine):
            rec = records[tid]
            steps = {t: s for t, s in by_traj[tid].items()
                     if any((tid, t, m) not in done for m in modes)}
            for t, s in list(steps.items()):
                if int(s.get("ctx", 0)) + args.max_new_tokens + 8 > capacity:
                    for m in modes:
                        fh.write(json.dumps({"kind": "sample", "traj_id": tid, "step": t,
                                             "mode": m, "skipped": "ctx_cap"}) + "\n")
                    del steps[t]
            if not steps:
                continue
            traj = to_evocua_trajectory(rec, image_root)
            t0 = time.perf_counter()
            try:
                for t, inputs in walk(engine.prefix, engine.cache, builder, traj, max(steps),
                                      steps, model.device, model.dtype, WalkStats()):
                    s = steps[t]
                    gold = (bench.gold_tool_calls(s) if bench is not None
                            else rec["steps"][t]["tool_calls"])
                    for m in modes:
                        gen = engine.generate(attn=m)
                        row = {"kind": "sample", "traj_id": tid, "step": t, "mode": m,
                               "ctx": int(inputs["input_ids"].shape[1]), "bin": s.get("bin"),
                               "budget": args.budget if m == "sparse" else None,
                               "n_gen": gen.n_tokens, "truncated": gen.truncated,
                               "decode_ms": gen.decode_ms,
                               **score_reply(tok.decode(gen.token_ids, skip_special_tokens=True),
                                             s, gold, args.coord_tol, bench)}
                        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                    fh.flush()
            except torch.OutOfMemoryError as e:
                torch.cuda.empty_cache()
                fh.write(json.dumps({"kind": "traj", "traj_id": tid,
                                     "error": f"OOM: {str(e).splitlines()[0]}"}) + "\n")
            finally:
                builder.clear_cache()
            print(f"[eval] {k + 1}/{len(mine)} {tid}: {len(steps)} steps in "
                  f"{time.perf_counter() - t0:.0f}s, peak "
                  f"{torch.cuda.max_memory_allocated() / GiB:.1f} GiB", flush=True)
    engine.close()
    return 0


# --------------------------------------------------------------------------- #
def report(args) -> int:
    rows = {}
    for d in args.run_dirs:
        for f in sorted(Path(d).glob("rows_shard*.jsonl")):
            for r in read_jsonl(f):
                if r.get("kind") == "sample" and not r.get("skipped") and "error" not in r:
                    rows[(r["traj_id"], r["step"], r["mode"])] = r
    metrics = ["match"] + (["strict"] if any("strict" in r for r in rows.values()) else [])
    keys = sorted({k[:2] for k in rows})
    out = {"n_samples": len(keys), "n_trajectories": len({k[0] for k in keys}), "modes": {}}
    for m in MODES:
        have = [k for k in keys if (*k, m) in rows]
        if not have:
            continue
        res = {"n": len(have)}
        for metric in metrics:
            vals = [float(rows[(*k, m)].get(metric, 0.0)) for k in have]
            res[metric] = sum(vals) / len(vals)
        out["modes"][m] = res
    if "dense" in out["modes"] and "sparse" in out["modes"]:
        for metric in metrics:
            pairs = defaultdict(list)
            for k in keys:
                if (*k, "dense") in rows and (*k, "sparse") in rows:
                    pairs[k[0]].append(float(rows[(*k, "sparse")].get(metric, 0.0))
                                       - float(rows[(*k, "dense")].get(metric, 0.0)))
            if pairs:
                mean, lo, hi = boot_ci(pairs, args.boot)
                out["modes"]["sparse"][f"{metric}_minus_dense"] = [round(mean, 4), round(lo, 4),
                                                                   round(hi, 4)]
                out["modes"]["sparse"]["agree_with_dense"] = sum(
                    am.replies_agree(rows[(*k, "sparse")]["pred_calls"],
                                     rows[(*k, "dense")]["pred_calls"])
                    for k in keys if (*k, "dense") in rows and (*k, "sparse") in rows
                ) / sum(len(v) for v in pairs.values())
    print(json.dumps(out, indent=1))
    if args.out:
        Path(args.out).write_text(json.dumps(out, indent=1))
    return 0


def main(argv=None) -> int:
    from sparsegui.engine import add_offload_args

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="decode and score")
    r.add_argument("--dataset", choices=("gui-longdep", "procua"), default="gui-longdep")
    r.add_argument("--gui-longdep", default=GUI_LONGDEP_REPO,
                   help="GUI-LongDep: Hub dataset id or local folder")
    r.add_argument("--samples", type=Path, help="procua: samples.jsonl of the build")
    r.add_argument("--set", default=None, help="procua: keep only rows of this set (e.g. test)")
    r.add_argument("--trajectories", type=Path, nargs="+", help="procua: trajectories.jsonl")
    r.add_argument("--image-root", type=Path, help="procua: ProCUA-SFT root (screenshots)")
    r.add_argument("--output-dir", type=Path, required=True)
    r.add_argument("--model", default="meituan/EvoCUA-8B-20260105")
    r.add_argument("--prefill-attn", default="flash_attention_2",
                   help="transformers attention implementation of the prefill")
    r.add_argument("--device", default="cuda:0")
    r.add_argument("--modes", default="dense,sparse")
    r.add_argument("--indexer", default=DEFAULT_INDEXER,
                   help="Hub id, released folder or .pt checkpoint")
    r.add_argument("--resident", type=Path, default=None,
                   help="resident-set JSON (default: the one stored with the checkpoint)")
    r.add_argument("--budget", type=int, default=DEFAULT_BUDGET)
    r.add_argument("--max-ctx", type=int, default=160_000, help="skip longer prompts")
    r.add_argument("--max-new-tokens", type=int, default=2048)
    r.add_argument("--decode-backend", default="flash")
    r.add_argument("--buckets", type=lambda x: [int(v) for v in x.split(",")], default=None)
    r.add_argument("--coord-tol", type=float, default=am.COORD_TOL)
    r.add_argument("--shard", default="0/1", help="i/n")
    add_offload_args(r)
    p = sub.add_parser("report", help="aggregate rows")
    p.add_argument("run_dirs", nargs="+")
    p.add_argument("--boot", type=int, default=10000)
    p.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    if args.cmd == "run" and args.dataset == "procua" and not (
            args.samples and args.trajectories and args.image_root):
        ap.error("--dataset procua needs --samples, --trajectories and --image-root")
    return run(args) if args.cmd == "run" else report(args)


if __name__ == "__main__":
    sys.exit(main())
