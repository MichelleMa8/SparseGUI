#!/usr/bin/env python
"""Calibrate the resident set (attention sinks + local window) of a backbone.

Collects dense attention statistics on validation steps (one GPU) and turns them into a
resident spec; ``--dump`` re-decides from saved statistics without a GPU.

    python scripts/calibrate_resident.py --collect 300 --data-dir data/procua \\
        --image-root /path/to/ProCUA-SFT --output-dir outputs/resident \\
        --out outputs/resident/resident.json
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

from sparsegui.indexer import resident as R


def collect(args) -> Path:
    import pyarrow as pa
    import pyarrow.parquet as pq
    import torch

    from sparsegui.agent.model import load_model
    from sparsegui.agent.prompt import EvoCUASequenceBuilder
    from sparsegui.data.procua import to_evocua_trajectory
    from sparsegui.data.sampling import WalkStats, attach_records, load_jobs, walk
    from sparsegui.engine.decoder import SharedPrefixDecoder
    from sparsegui.engine.kv_cache import StaticKVCache
    from sparsegui.indexer.teacher import DecodeQueryCapture, greedy_decode_capture
    from sparsegui.utils import eos_ids

    args.output_dir.mkdir(parents=True, exist_ok=True)
    jobs = load_jobs(args.data_dir / "samples.jsonl", sets=(args.set,), ctx_cap=args.ctx_cap)
    random.Random(args.seed).shuffle(jobs)
    picked, n = [], 0
    for j in jobs:                       # whole trajectories until >= N sampled steps
        if n >= args.collect:
            break
        picked.append(j)
        n += j.n_samples
    attach_records(picked, args.data_dir / "trajectories.jsonl")
    print(f"[collect] {len(picked)} {args.set} trajectories, {n} sampled steps", flush=True)

    model, proc = load_model(args.model, attn_implementation=args.prefill_attn,
                             device_map={"": args.device})
    model.requires_grad_(False)
    dev, dt = model.device, model.dtype
    cache = StaticKVCache.from_config(model.config, max(j.max_ctx for j in picked) + 16,
                                      dtype=dt, device=dev)
    dec = SharedPrefixDecoder(model, eos_ids(model), max_new_tokens=1)
    builder = EvoCUASequenceBuilder(proc)
    (args.output_dir / "run.json").write_text(json.dumps(dict(
        model=str(args.model), seed=args.seed, n_traj=len(picked), n_samples=n,
        trajectories=[j.traj_id for j in picked]), indent=2))

    records, t0 = [], time.perf_counter()
    with DecodeQueryCapture(model) as cap, torch.no_grad():
        for j in picked:
            traj = to_evocua_trajectory(j.record, args.image_root)
            for t, inputs in walk(dec, cache, builder, traj, j.last_step, j.steps, dev, dt,
                                  WalkStats()):
                P = int(inputs["input_ids"].shape[1])
                greedy_decode_capture(dec, cap, 1)                # the action query only
                stats = R.sample_statistics(cap, cache, P)
                cap.clear()
                dec.rewind()
                records.append({"traj_id": j.traj_id, "step": t, "seq_len": P,
                                "bin": j.steps[t].get("bin"), **stats})
                if len(records) % 10 == 0:
                    print(f"[collect] {len(records)}/{n} samples, "
                          f"{time.perf_counter() - t0:.0f}s, P={P}", flush=True)
            builder.clear_cache()
    dump = args.output_dir / "calibration.parquet"
    pq.write_table(pa.Table.from_pylist(records), dump, compression="zstd")
    print(f"[write] {dump} ({len(records)} samples, {time.perf_counter() - t0:.0f}s)", flush=True)
    return dump


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--collect", type=int, default=0, metavar="N",
                    help="collect statistics on >= N sampled steps first (GPU)")
    ap.add_argument("--dump", type=Path, default=None, help="existing calibration.parquet")
    ap.add_argument("--out", type=Path, required=True, help="resident spec (JSON) to write")
    ap.add_argument("--data-dir", type=Path, default=None,
                    help="dataset of scripts/build_train_data.py")
    ap.add_argument("--image-root", type=Path, default=None, help="ProCUA-SFT root (screenshots)")
    ap.add_argument("--set", default="val", help="samples.jsonl set to calibrate on")
    ap.add_argument("--model", default="meituan/EvoCUA-8B-20260105")
    ap.add_argument("--prefill-attn", default="flash_attention_2")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--backbone", default=None, help="name stored in the spec")
    ap.add_argument("--ctx-cap", type=int, default=160_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--output-dir", type=Path, default=Path("outputs/resident"))
    ap.add_argument("--drain-ratio", type=float, default=R.DRAIN_RATIO)
    ap.add_argument("--local-mean", type=float, default=R.LOCAL_MEAN_THRESHOLD)
    a = ap.parse_args()

    if a.collect:
        if a.data_dir is None or a.image_root is None:
            ap.error("--collect needs --data-dir and --image-root")
        dump = collect(a)
    elif a.dump is not None:
        dump = a.dump
    else:
        ap.error("give --collect N or --dump FILE")
    spec = R.decide_from_dump(dump, backbone=a.backbone or Path(str(a.model)).name,
                              drain_ratio=a.drain_ratio, local_mean=a.local_mean)
    spec.evidence["split"] = f"{a.set} (full history)"
    a.out.parent.mkdir(parents=True, exist_ok=True)
    spec.save(a.out)
    print(json.dumps({"head_positions": spec.head_positions, "tail_window": spec.tail_window,
                      "sink_layers": spec.evidence["sink_layers"],
                      "sink_mass_mean": round(spec.evidence["sink_mass_mean"], 4),
                      "local_mass_mean": round(spec.evidence["local_mass_mean"], 4)}, indent=2))
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
