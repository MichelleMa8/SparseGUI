#!/usr/bin/env python
"""Per-step latency of one full-history trajectory: dense vs Indexer-sparse decoding.

Replays the trajectory with the prefix cache and, at every step, decodes the same
(teacher-forced) reply in each mode. Writes per-step prefill / decode times and peak
memory to ``steps.jsonl`` and totals to ``summary.json``.

    python scripts/bench_latency.py --trajectories data/procua/trajectories.jsonl \\
        --traj-id <id> --image-root /path/to/ProCUA-SFT \\
        --output-dir outputs/latency
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

import torch

from sparsegui import DEFAULT_BUDGET
from sparsegui.hub import DEFAULT_INDEXER
from sparsegui.utils import GiB


class VisionTimer:
    """CUDA events around every call of the vision tower."""

    def __init__(self, visual):
        self.events: list[tuple] = []
        visual.register_forward_pre_hook(self._pre)
        visual.register_forward_hook(self._post)

    def _pre(self, *_):
        e = torch.cuda.Event(enable_timing=True)
        e.record()
        self.events.append((e, None))

    def _post(self, *_):
        e = torch.cuda.Event(enable_timing=True)
        e.record()
        self.events[-1] = (self.events[-1][0], e)

    def reset(self):
        self.events = []

    def ms(self) -> float:
        torch.cuda.synchronize()
        return float(sum(s.elapsed_time(e) for s, e in self.events if e is not None))


def median_run(runs: list[dict]) -> dict:
    out = dict(runs[0])
    for k in ("prepare_ms", "first_ms", "rest_ms"):
        out[k] = statistics.median(r[k] for r in runs)
    out["decode_ms"] = out["prepare_ms"] + out["first_ms"] + out["rest_ms"]
    out["steady_ms_per_token"] = out["rest_ms"] / max(out["n_tokens"] - 1, 1)
    out["reps"] = len(runs)
    out.pop("argmax", None)
    return out


def main(argv=None) -> int:
    from sparsegui.engine import add_offload_args

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--trajectories", type=Path, required=True)
    ap.add_argument("--traj-id", required=True)
    ap.add_argument("--image-root", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--model", default="meituan/EvoCUA-8B-20260105")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--indexer", default=DEFAULT_INDEXER,
                    help="Hub id, released folder or .pt checkpoint")
    ap.add_argument("--resident", type=Path, default=None,
                    help="resident-set JSON (default: the one stored with the checkpoint)")
    ap.add_argument("--budget", type=int, default=DEFAULT_BUDGET)
    ap.add_argument("--modes", default="dense,sparse")
    ap.add_argument("--max-steps", type=int, default=100)
    ap.add_argument("--ctx-cap", type=int, default=158_000, help="stop before longer prompts")
    ap.add_argument("--capacity", type=int, default=160_100)
    ap.add_argument("--max-new-tokens", type=int, default=2048,
                    help="as the server's --max-new-tokens: sizes the decode bucket")
    ap.add_argument("--reps", type=int, default=1, help="decode repetitions per step (median)")
    ap.add_argument("--forced", choices=("greedy", "dataset"), default="greedy")
    ap.add_argument("--forced-file", type=Path, default=None,
                    help="steps.jsonl of an earlier run: decode its replies")
    ap.add_argument("--decode-backend", default="flash")
    ap.add_argument("--buckets", type=lambda x: [int(v) for v in x.split(",")], default=None)
    add_offload_args(ap)
    args = ap.parse_args(argv)

    from sparsegui.agent.model import load_model
    from sparsegui.agent.prompt import EvoCUASequenceBuilder
    from sparsegui.data.procua import to_evocua_trajectory
    from sparsegui.data.sampling import step_inputs
    from sparsegui.engine import Engine
    from sparsegui.indexer import load_indexer, resolve_resident

    modes = [m for m in args.modes.split(",") if m]
    if args.kv_offload:
        modes = ["sparse"]
    rec = next((json.loads(line) for line in open(args.trajectories, encoding="utf-8")
                if json.loads(line)["id"] == args.traj_id), None)
    if rec is None:
        raise SystemExit(f"{args.traj_id} not in {args.trajectories}")
    ok = [i for i, s in enumerate(rec["steps"]) if int(s["ctx"]) <= args.ctx_cap]
    if not ok:
        raise SystemExit(f"{args.traj_id}: no step within --ctx-cap {args.ctx_cap}")
    last = min(max(ok), args.max_steps - 1)
    forced = {}
    if args.forced_file:
        forced = {r["step"]: r["reply_tokens"] for r in map(json.loads, open(args.forced_file))
                  if r.get("kind") == "step" and r.get("traj_id") == args.traj_id}

    model, proc = load_model(args.model, attn_implementation="flash_attention_2",
                             device_map={"": args.device})
    model.requires_grad_(False)
    sparse = "sparse" in modes
    indexer = load_indexer(args.indexer, device=model.device) if sparse else None
    engine = Engine(model, attn=modes[0], indexer=indexer,
                    resident=resolve_resident(args.resident, indexer) if sparse else None,
                    capacity=args.capacity,
                    max_new_tokens=args.max_new_tokens, budget=args.budget,
                    backend=args.decode_backend, buckets=args.buckets, offload=args.kv_offload,
                    offload_cand=args.offload_cand, offload_ws_rows=args.offload_ws_rows,
                    offload_host_capacity=args.offload_host_capacity)
    if args.kv_offload:
        engine.decoder("sparse").auto_prefetch = False   # prefetch outside the timed decode
    vit = VisionTimer(model.model.visual)
    builder = EvoCUASequenceBuilder(proc)
    tok = proc.tokenizer
    traj = to_evocua_trajectory(rec, args.image_root)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "run.json").write_text(json.dumps(
        dict(traj_id=args.traj_id, last_step=last, modes=modes, argv=sys.argv), indent=2,
        default=str))

    totals = {m: 0.0 for m in modes}
    prefill_total = 0.0
    with open(args.output_dir / "steps.jsonl", "w") as fh:
        for t, inputs, inc in builder.iter_full_history(traj, steps=range(last + 1)):
            P = int(inputs["input_ids"].shape[1])
            torch.cuda.reset_peak_memory_stats()
            vit.reset()
            gpu = step_inputs(inputs, inc, model.device, model.dtype)
            pre_ms = engine.prefill(gpu) if inc is None else engine.extend(gpu, inc.prev_len,
                                                                          start=inc.start)
            vit_ms = vit.ms()
            if t in forced:
                tokens = forced[t]
            elif args.forced == "dataset":
                ids = tok(traj.replies[t], add_special_tokens=False)["input_ids"]
                tokens = (list(ids) + [sorted(engine.prefix.eos)[0]])[: args.max_new_tokens]
            else:                                        # the greedy dense reply if dense runs
                tokens = list(engine.generate(attn="dense" if "dense" in modes else modes[0]).token_ids)
            dec = {}
            for k in range(len(modes)):                  # rotate the order per step
                m = modes[(t + k) % len(modes)]
                dec[m] = median_run([engine.decode_forced(tokens, attn=m) for _ in range(args.reps)])
            if args.kv_offload:
                engine.cache.prefetch_first()
            row = {"kind": "step", "traj_id": args.traj_id, "step": t, "ctx": P,
                   "n_new_tokens": P - 1 - (0 if inc is None else inc.start),
                   "n_reply_tokens": len(tokens), "reply_tokens": tokens,
                   "prefill_ms": pre_ms, "vit_ms": vit_ms, "lm_prefill_ms": pre_ms - vit_ms,
                   "decode": dec, "peak_alloc_gib": torch.cuda.max_memory_allocated() / GiB}
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            prefill_total += pre_ms
            for m in modes:
                totals[m] += dec[m]["decode_ms"]
            print(f"[latency] step {t} ctx={P} prefill={pre_ms:.0f}ms (vit {vit_ms:.0f}) " +
                  " ".join(f"{m}={dec[m]['steady_ms_per_token']:.1f}ms/tok" for m in modes),
                  flush=True)
    summary = {"traj_id": args.traj_id, "n_steps": last + 1, "prefill_ms_total": prefill_total,
               "decode_ms_total": totals,
               "model_ms_total": {m: prefill_total + totals[m] for m in modes}}
    if "dense" in totals and "sparse" in totals:
        summary["decode_speedup"] = totals["dense"] / totals["sparse"]
        summary["model_speedup"] = ((prefill_total + totals["dense"])
                                    / (prefill_total + totals["sparse"]))
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    engine.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
