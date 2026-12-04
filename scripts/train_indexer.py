#!/usr/bin/env python
"""Train the Indexer against the frozen dense EvoCUA model.

Each GPU walks whole trajectories with the prefix cache; at every sampled step the model
replies greedily and the Indexer is fitted to its attention. Defaults come from
``configs/train_indexer.yaml``; the final weights are ``<output-dir>/indexer.pt`` and an
interrupted run resumes from ``ckpt_last.pt``.

    torchrun --standalone --nproc_per_node 8 scripts/train_indexer.py \\
        --config configs/train_indexer.yaml --data-dir data/procua \\
        --image-root /path/to/ProCUA-SFT --output-dir runs/indexer
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
import traceback
from pathlib import Path

import torch

from sparsegui import DEFAULT_BUDGET
from sparsegui.utils import GiB


def parse_args(argv=None):
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", type=Path, default=None, help="YAML file of defaults")
    known, _ = pre.parse_known_args(argv)
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0], parents=[pre])
    ap.add_argument("--data-dir", type=Path, required=True,
                    help="dataset of scripts/build_train_data.py (samples / trajectories.jsonl)")
    ap.add_argument("--image-root", type=Path, required=True, help="ProCUA-SFT root (screenshots)")
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--model", default="meituan/EvoCUA-8B-20260105")
    ap.add_argument("--resident", type=Path, default=Path("configs/resident_evocua_8b.json"))
    ap.add_argument("--set", default="train_indexer", help="samples.jsonl set to train on")
    ap.add_argument("--trajs", nargs="*", default=None, help="only these trajectory ids")
    ap.add_argument("--limit-trajs", type=int, default=0, help="first N trajectories of the schedule")
    ap.add_argument("--index-dim", type=int, default=128, help="d_r")
    ap.add_argument("--ctx-cap", type=int, default=160_000)
    ap.add_argument("--max-new-tokens", type=int, default=256,
                    help="greedy reply cap (every decoding query is supervised)")
    ap.add_argument("--budgets", default=str(DEFAULT_BUDGET), help="selection metrics logged")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--betas", type=float, nargs=2, default=(0.9, 0.99))
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup-steps", type=int, default=20)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--rounds-per-step", type=int, default=1)
    ap.add_argument("--buckets", type=int, default=4, help="learning-curve checkpoints")
    ap.add_argument("--val-trajs", type=int, default=16,
                    help="val trajectories evaluated at each bucket end (0 = none)")
    ap.add_argument("--val-init", action="store_true", help="also evaluate before training")
    ap.add_argument("--save-every", type=int, default=20, help="updates between ckpt_last")
    ap.add_argument("--block-elems", type=int, default=1 << 26,
                    help="float32 elements per teacher / loss block (256 MiB)")
    ap.add_argument("--prefill-attn", default="flash_attention_2", choices=["flash_attention_2", "sdpa"])
    ap.add_argument("--no-prefetch", action="store_true")
    ap.add_argument("--seed", type=int, default=20261023)
    ap.add_argument("--no-resume", action="store_true")
    if known.config:
        from sparsegui.utils import yaml_defaults
        yaml_defaults(ap, known.config)
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    from sparsegui.utils import dist_setup

    rank, world, local = dist_setup()
    try:
        return train(args, rank, world, local)
    except Exception:
        traceback.print_exc()
        return 1
    finally:
        import torch.distributed as dist
        if dist.is_initialized():
            dist.destroy_process_group()


def train(args, rank: int, world: int, local: int) -> int:
    import torch.distributed as dist

    from sparsegui.data.sampling import attach_records, load_jobs, round_schedule
    from sparsegui.indexer import Indexer, IndexerConfig, ResidentSpec, save_indexer
    from sparsegui.indexer.model import read_checkpoint
    from sparsegui.indexer.teacher import TeacherRunner, summarize
    from sparsegui.utils import all_gather_list, is_dist

    main_proc = rank == 0

    def log(*a):
        if main_proc:
            print(*a, flush=True)

    torch.set_float32_matmul_precision("high")      # TF32 matmuls (float32 accumulation)
    out = args.output_dir
    if main_proc:
        out.mkdir(parents=True, exist_ok=True)
    if is_dist():
        dist.barrier()
    device = torch.device("cuda", local)
    budgets = tuple(int(b) for b in str(args.budgets).split(",") if b)
    resident = ResidentSpec.load(args.resident)
    samples, trajectories = args.data_dir / "samples.jsonl", args.data_dir / "trajectories.jsonl"

    # --- data ---------------------------------------------------------------------
    jobs = load_jobs(samples, sets=(args.set,), ctx_cap=args.ctx_cap, traj_ids=args.trajs)
    if not jobs:
        raise RuntimeError("no training trajectories")
    rounds, bucket_ends = round_schedule(jobs, world, args.buckets, args.seed)
    if args.limit_trajs:
        keep, n = [], 0
        for r in rounds:
            if n >= args.limit_trajs:
                break
            keep.append(r[: args.limit_trajs - n])
            n += len(keep[-1])
        rounds = keep
        bucket_ends = sorted({min(e, len(rounds)) for e in bucket_ends})
    mine = [r[rank] for r in rounds if rank < len(r)]
    attach_records([jobs[i] for i in mine], trajectories)
    val_jobs = []
    if args.val_trajs:
        val_all = load_jobs(samples, sets=("val",), ctx_cap=args.ctx_cap)
        random.Random(args.seed).shuffle(val_all)
        val_jobs = sorted(val_all[: args.val_trajs], key=lambda j: -j.cost())
        attach_records(val_jobs[rank::world], trajectories)
    capacity = max([jobs[i].max_ctx for i in mine] + [j.max_ctx for j in val_jobs[rank::world]]
                   + [1]) + args.max_new_tokens + 16
    steps_per_round = max(1, args.rounds_per_step)
    n_steps = math.ceil(len(rounds) / steps_per_round)
    milestones = {}                                  # update -> % of trajectories
    for k, e in enumerate(bucket_ends):
        milestones[max(1, math.ceil(e / steps_per_round))] = round(100 * (k + 1) / args.buckets)
    n_samples = sum(jobs[i].n_samples for r in rounds for i in r)
    log(f"[plan] {sum(len(r) for r in rounds)} trajectories / {n_samples} samples "
        f"({len(jobs)} available), {len(rounds)} rounds x world {world}, {n_steps} updates; "
        f"milestones {milestones}; KV capacity (rank 0) {capacity}")

    # --- model and Indexer ------------------------------------------------------------
    runner = TeacherRunner(args, device, capacity, main_proc)
    cfg = IndexerConfig.from_model_config(runner.model.config, index_dim=args.index_dim)
    torch.manual_seed(args.seed)
    indexer = Indexer(cfg).to(device)
    if is_dist():
        for p in indexer.parameters():
            dist.broadcast(p.data, 0)
    opt = torch.optim.AdamW(indexer.parameters(), lr=args.lr, betas=tuple(args.betas),
                            weight_decay=args.weight_decay)
    warm = max(1, args.warmup_steps)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm))
    log(f"[indexer] {indexer.n_params()} parameters; weights {runner.weights_gib:.2f} GiB, "
        f"KV cache {runner.cache.nbytes() / GiB:.2f} GiB")

    step, n_updates = 0, 0
    last = out / "ckpt_last.pt"
    if not args.no_resume and last.exists():
        _, sd, payload = read_checkpoint(last)
        indexer.load_state_dict(sd)
        opt.load_state_dict(payload["optimizer"])
        sched.load_state_dict(payload["scheduler"])
        step, n_updates = int(payload["step"]), int(payload.get("n_updates", 0))
        log(f"[resume] from {last} at step {step}")

    run_info = {"args": {k: str(v) for k, v in vars(args).items()},
                "world_size": world, "n_steps": n_steps,
                "milestones": milestones, "n_rounds": len(rounds),
                "n_trajectories": sum(len(r) for r in rounds), "n_samples": n_samples,
                "indexer_config": cfg.as_dict(), "n_params": indexer.n_params(),
                "budgets": budgets, "capacity_rank0": capacity,
                "resident": {"head": resident.head_positions, "tail": resident.tail_window},
                "val_trajs": [j.traj_id for j in val_jobs]}
    if main_proc:
        (out / "run.json").write_text(json.dumps(run_info, indent=1))

    def save(path):
        if main_proc:
            save_indexer(path, indexer, step=step, n_updates=n_updates,
                         optimizer=opt.state_dict(), scheduler=sched.state_dict(), run=run_info)

    sample_log = (out / f"samples_rank{rank}.jsonl").open("a")

    def validate(tag):
        t = time.perf_counter()
        indexer.eval()
        recs = []
        for j in val_jobs[rank::world]:
            recs.extend(runner.run(j, indexer, resident, False, budgets))
        indexer.train()
        recs = all_gather_list([r for r in recs if r.get("ok")])
        if main_proc:
            line = {"step": step, "tag": tag, "n": len(recs), "seconds": time.perf_counter() - t,
                    **summarize(recs)}
            with (out / "val_log.jsonl").open("a") as fh:
                fh.write(json.dumps(line) + "\n")
            print(f"[val:{tag}] step {step} n={len(recs)} " + json.dumps(
                {k: v for k, v in line.items() if k.startswith("all:")}), flush=True)

    if args.val_init and step == 0 and val_jobs:
        validate("init")

    train_log = (out / "train_log.jsonl").open("a") if main_proc else None
    keys = ["loss", "kl"] + [f"{m}@{B}" for B in budgets for m in ("coverage", "recall")]
    params = list(indexer.parameters())
    indexer.train()
    while step < n_steps:
        t0 = time.perf_counter()
        acc = torch.zeros(len(keys) + 1, dtype=torch.float64, device=device)
        stats = torch.zeros(5, dtype=torch.float64, device=device)   # ok, fail, queries, tok, trajs
        for r in rounds[step * steps_per_round:(step + 1) * steps_per_round]:
            if rank >= len(r):
                continue
            for rec in runner.run(jobs[r[rank]], indexer, resident, True, budgets, sample_log):
                if not rec.get("ok"):
                    stats[1] += 1
                    continue
                stats[0] += 1
                stats[2] += rec["n_queries"]
                stats[3] += rec["prompt_len"]
                for i, k in enumerate(keys):
                    acc[i] += rec["metrics"].get(k, 0.0)
                acc[-1] += 1
            stats[4] += 1
        # gradient all-reduce (sum), / global sample count, clip, update
        count = acc[-1:].clone()
        if is_dist():
            dist.all_reduce(count, op=dist.ReduceOp.SUM)
        for p in params:
            if p.grad is None:
                p.grad = torch.zeros_like(p)
        flat = torch.cat([p.grad.reshape(-1) for p in params])
        if is_dist():
            dist.all_reduce(flat, op=dist.ReduceOp.SUM)
        c = float(count[0])
        if c > 0:
            flat /= c
            off = 0
            for p in params:
                p.grad.copy_(flat[off: off + p.numel()].view_as(p))
                off += p.numel()
            torch.nn.utils.clip_grad_norm_(params, args.grad_clip)
            opt.step()
            sched.step()
            n_updates += 1
        opt.zero_grad(set_to_none=True)
        if is_dist():
            dist.all_reduce(acc, op=dist.ReduceOp.SUM)
            dist.all_reduce(stats, op=dist.ReduceOp.SUM)
        step += 1
        if main_proc:
            ok = max(float(stats[0]), 1.0)
            line = {"step": step, "seconds": time.perf_counter() - t0,
                    "lr": sched.get_last_lr()[0], "ok": int(stats[0]), "failed": int(stats[1]),
                    "trajectories": int(stats[4]), "mean_queries": float(stats[2]) / ok,
                    "mean_prompt_len": float(stats[3]) / ok,
                    "n_updates": n_updates,
                    "indexer": ({k: float(acc[i] / acc[-1]) for i, k in enumerate(keys)}
                                | {"n": int(acc[-1])}) if acc[-1] > 0 else {}}
            train_log.write(json.dumps(line) + "\n")
            train_log.flush()
            print(f"[train] step {step}/{n_steps} {line['seconds']:.0f}s ok {line['ok']} "
                  f"fail {line['failed']} P~{line['mean_prompt_len']:.0f} " +
                  " ".join(f"{k}={v:.4f}" for k, v in line["indexer"].items() if k != "n") +
                  f"  peak {torch.cuda.max_memory_allocated(device) / GiB:.1f} GiB", flush=True)
        if step in milestones:
            pct = milestones[step]
            save(out / f"ckpt_data{pct:03d}.pt")
            save(last)
            if val_jobs:
                validate(f"data{pct:03d}")
        elif args.save_every and step % args.save_every == 0:
            save(last)
    save(out / "indexer.pt")
    sample_log.close()
    if main_proc:
        train_log.close()
        print(f"[done] {step} steps, {n_updates} updates; final weights {out / 'indexer.pt'}",
              flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
