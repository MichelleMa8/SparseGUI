#!/usr/bin/env python
"""Minimal SparseGUI inference: decode one EvoCUA step densely and with the Indexer.

Rebuilds the full-history prompt, prefills it once and decodes the next action twice from
the same KV cache. The Indexer defaults to the released checkpoint on the Hugging Face Hub
(``M-Ma/SparseGUI-Indexer``); ``--indexer`` also takes a ``.pt`` file of your own training.

    # a sample of the GUI-LongDep benchmark (M-Ma/GUI-LongDep, downloaded on first use)
    python examples/sparse_decode.py --sample lr-0000

    # your own screenshots and previous replies
    python examples/sparse_decode.py \\
        --instruction "Open the settings and turn on dark mode." \\
        --screenshots step0.png step1.png step2.png --replies replies.json

    # a step of a ProCUA-SFT trajectory built by scripts/build_train_data.py
    python examples/sparse_decode.py --indexer runs/indexer/indexer.pt \\
        --trajectories data/procua/trajectories.jsonl --traj-id <id> --step 30 \\
        --image-root /path/to/ProCUA-SFT
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from sparsegui.hub import DEFAULT_INDEXER, GUI_LONGDEP_REPO


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default="meituan/EvoCUA-8B-20260105")
    ap.add_argument("--indexer", default=DEFAULT_INDEXER,
                    help="Hub id, released folder or .pt checkpoint")
    ap.add_argument("--resident", type=Path, default=None,
                    help="resident-set JSON (default: the one stored with the checkpoint)")
    ap.add_argument("--budget", type=int, default=2048)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--sample", default=None, help="GUI-LongDep sample id, e.g. lr-0000")
    ap.add_argument("--gui-longdep", default=GUI_LONGDEP_REPO,
                    help="GUI-LongDep: Hub dataset id or local folder")
    ap.add_argument("--instruction", default=None)
    ap.add_argument("--screenshots", type=Path, nargs="*", default=None)
    ap.add_argument("--replies", type=Path, default=None, help="JSON list of previous replies")
    ap.add_argument("--trajectories", type=Path, default=None)
    ap.add_argument("--traj-id", default=None)
    ap.add_argument("--step", type=int, default=None)
    ap.add_argument("--image-root", type=Path, default=None)
    args = ap.parse_args()
    if args.sample is None and args.trajectories is None and not (
            args.screenshots and args.instruction):
        ap.error("give --sample, --instruction and --screenshots, "
                 "or --trajectories and --traj-id")
    if args.trajectories is not None and args.traj_id is None:
        ap.error("--trajectories needs --traj-id")

    from sparsegui.agent.actions import parse_evocua_reply
    from sparsegui.agent.model import load_model
    from sparsegui.agent.prompt import EvoCUASequenceBuilder, EvoCUATrajectory
    from sparsegui.engine import Engine
    from sparsegui.indexer import load_indexer, resolve_resident
    from sparsegui.utils import to_device

    # ---- the trajectory up to the current step
    bench = sample = None
    if args.sample:
        from sparsegui.data.gui_longdep import load_gui_longdep
        from sparsegui.data.procua import to_evocua_trajectory
        bench = load_gui_longdep(args.gui_longdep)
        sample = next((s for s in bench.samples if s["sample_id"] == args.sample), None)
        if sample is None:
            raise SystemExit(f"no sample {args.sample!r} in GUI-LongDep")
        traj = to_evocua_trajectory(bench.records[sample["traj_id"]], bench.root)
        step = int(sample["step"])
    elif args.trajectories:
        rec = next(r for r in map(json.loads, open(args.trajectories)) if r["id"] == args.traj_id)
        from sparsegui.data.procua import to_evocua_trajectory
        traj = to_evocua_trajectory(rec, args.image_root)
        step = rec["n_steps"] - 1 if args.step is None else args.step
    else:
        replies = json.loads(args.replies.read_text()) if args.replies else []
        shots = args.screenshots[: len(replies) + 1]
        traj = EvoCUATrajectory(instruction=args.instruction, screenshots=shots, replies=replies)
        step = len(shots) - 1

    # ---- model, Indexer, resident set
    model, proc = load_model(args.model, device_map={"": args.device})
    indexer = load_indexer(args.indexer, device=model.device)
    resident = resolve_resident(args.resident, indexer)

    # ---- the full-history prompt of `step`, exactly as the agent would send it
    builder = EvoCUASequenceBuilder(proc)
    inputs = builder.build_hf_inputs(traj, step, history_n=None)
    P = int(inputs["input_ids"].shape[1])
    print(f"prompt: {P} tokens, {step + 1} screenshots")

    # ---- one engine, one prefill, two decodes from the same cache
    engine = Engine(model, attn="sparse", indexer=indexer, resident=resident,
                    capacity=P + args.max_new_tokens + 8, max_new_tokens=args.max_new_tokens,
                    budget=args.budget)
    prefill_ms = engine.prefill(to_device(inputs, model.device, model.dtype), chunk=32768)
    print(f"prefill: {prefill_ms:.0f} ms")
    for attn in ("dense", "sparse"):
        gen = engine.generate(attn=attn, tokenizer=proc.tokenizer)
        calls = parse_evocua_reply(gen.text).calls
        print(f"\n=== {attn}: {gen.n_tokens} tokens, {gen.decode_ms / max(gen.n_tokens, 1):.1f} ms/token")
        print(gen.text.strip())
        print("tool calls:", json.dumps(calls, ensure_ascii=False))
        if bench is not None:
            r = bench.score(sample, gen.text)
            print(f"GUI-LongDep score: correct={r['correct']} reasons={r['reasons']}")
    if bench is not None:
        print("gold action:", json.dumps(sample["gold_action"], ensure_ascii=False))


if __name__ == "__main__":
    main()
