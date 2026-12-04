#!/usr/bin/env python
"""Offline evaluation of a trained Indexer against the dense teacher.

Reports coverage@B / recall@B / KL per context-length bin, using the same code path
as training.

    torchrun --standalone --nproc_per_node 8 scripts/eval_indexer.py \\
        --indexer runs/indexer/indexer.pt --data-dir data/procua --output-dir outputs/eval_indexer \\
        --image-root /path/to/ProCUA-SFT --sets val test
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

import torch

from sparsegui import DEFAULT_BUDGET
from sparsegui.hub import DEFAULT_INDEXER


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--indexer", default=DEFAULT_INDEXER,
                    help="Hub id, released folder or .pt checkpoint")
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--image-root", type=Path, required=True)
    ap.add_argument("--sets", nargs="+", default=["val"])
    ap.add_argument("--limit-trajs", type=int, default=0)
    ap.add_argument("--model", default="meituan/EvoCUA-8B-20260105")
    ap.add_argument("--resident", type=Path, default=None,
                    help="resident-set JSON (default: the one stored with the checkpoint)")
    ap.add_argument("--ctx-cap", type=int, default=160_000)
    ap.add_argument("--budgets", default=str(DEFAULT_BUDGET))
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--block-elems", type=int, default=1 << 26)
    ap.add_argument("--prefill-attn", default="flash_attention_2", choices=["flash_attention_2", "sdpa"])
    ap.add_argument("--no-prefetch", action="store_true")
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--tag", default="", help="suffix of the output file names")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    from sparsegui.utils import dist_setup

    rank, world, local = dist_setup()
    try:
        return run(args, rank, world, local)
    except Exception:
        traceback.print_exc()
        return 1
    finally:
        import torch.distributed as dist
        if dist.is_initialized():
            dist.destroy_process_group()


def run(args, rank, world, local) -> int:
    from sparsegui.data.sampling import attach_records, load_jobs
    from sparsegui.indexer import load_indexer, resolve_resident
    from sparsegui.indexer.teacher import TeacherRunner, summarize
    from sparsegui.utils import all_gather_list

    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda", local)
    budgets = tuple(int(b) for b in args.budgets.split(",") if b)
    indexer = load_indexer(args.indexer, device=device)
    resident = resolve_resident(args.resident, indexer)
    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    runner = None
    for s in args.sets:
        jobs = load_jobs(args.data_dir / "samples.jsonl", sets=(s,), ctx_cap=args.ctx_cap)
        jobs.sort(key=lambda j: (-j.cost(), j.traj_id))
        if args.limit_trajs:
            jobs = jobs[: args.limit_trajs]
        mine = jobs[rank::world]                      # cost-sorted round robin
        attach_records(mine, args.data_dir / "trajectories.jsonl")
        if runner is None:
            # one cache for every set: size it for the largest step anywhere
            cap = max([j.max_ctx for j in mine] + [1, args.ctx_cap]) + args.max_new_tokens + 16
            runner = TeacherRunner(args, device, cap, rank == 0)
        t0 = time.perf_counter()
        recs = []
        tag = f"eval_{s}{('_' + args.tag) if args.tag else ''}"
        with (out_dir / f"{tag}_samples.rank{rank}.jsonl").open("w") as fh:
            for k, j in enumerate(mine):
                recs.extend(runner.run(j, indexer, resident, False, budgets, fh))
                if rank == 0 and (k + 1) % 10 == 0:
                    print(f"[{tag}] rank 0: {k + 1}/{len(mine)} trajectories, "
                          f"{time.perf_counter() - t0:.0f}s", flush=True)
        recs = all_gather_list(recs)
        if rank == 0:
            ok = [r for r in recs if r.get("ok")]
            summary = {"set": s, "indexer": str(args.indexer), "budgets": budgets,
                       "n_samples": len(ok), "n_failed": len(recs) - len(ok),
                       "n_trajectories": len(jobs), "seconds": time.perf_counter() - t0,
                       "resident": str(args.resident),
                       **summarize(ok)}
            (out_dir / f"{tag}.json").write_text(json.dumps(summary, indent=1))
            with (out_dir / f"{tag}_samples.jsonl").open("w") as fh:
                for r in recs:
                    fh.write(json.dumps(r) + "\n")
            print(f"[{tag}] {len(ok)} samples: " + json.dumps(
                {k: round(v, 4) for k, v in summary.items()
                 if k.startswith("all:") and isinstance(v, float)}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
