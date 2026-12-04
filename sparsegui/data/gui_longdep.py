"""GUI-LongDep (``M-Ma/GUI-LongDep``): the long-range dependency benchmark.

The dataset ships its own loader, scorer (``score.py``) and EvoCUA adapter
(``adapters/evocua``). This module downloads it, imports that code from the dataset
folder (so there is one scorer) and turns its trajectories into the records the rest of
this package uses (``scripts/build_train_data.py`` format).

    bench = load_gui_longdep()                  # Hub id or local folder
    rec = bench.records[sample["traj_id"]]      # instruction, steps (screenshot, reply, ...)
    traj = to_evocua_trajectory(rec, bench.root)
    result = bench.score(sample, raw_reply)     # {"correct", "action", "reasons"}
"""
from __future__ import annotations

import importlib
import importlib.util
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

from sparsegui.hub import GUI_LONGDEP_REPO, resolve_dataset

from .procua import ctx_bin


def _read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _load_file(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    no_pyc, sys.dont_write_bytecode = sys.dont_write_bytecode, True
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.dont_write_bytecode = no_pyc
    return mod


def _evocua_reply_module(root: Path) -> ModuleType:
    """``adapters/evocua/reply.py`` of the dataset (standard library only)."""
    sys.path.insert(0, str(root))
    no_pyc, sys.dont_write_bytecode = sys.dont_write_bytecode, True   # keep the HF cache clean
    try:
        return importlib.import_module("adapters.evocua.reply")
    finally:
        sys.dont_write_bytecode = no_pyc
        sys.path.remove(str(root))


@dataclass
class GUILongDep:
    root: Path
    samples: list[dict]          # data/test.jsonl, plus ``ctx`` / ``bin`` (prompt length)
    records: dict[str, dict]     # traj_id -> record with EvoCUA replies (to_evocua_trajectory)
    scorer: ModuleType           # the dataset's score.py
    reply: ModuleType            # the dataset's adapters/evocua/reply.py

    def score(self, sample: dict, response: str) -> dict:
        """Score a raw EvoCUA reply with the benchmark's scorer."""
        rec = self.records[sample["traj_id"]]
        actions = self.reply.to_actions(response, rec["width"], rec["height"])
        return {**self.scorer.score(sample, actions), "pred_actions": actions}

    def gold_tool_calls(self, sample: dict) -> list[dict]:
        """The gold action as EvoCUA tool calls (coordinates on the 0..999 grid)."""
        rec = self.records[sample["traj_id"]]
        return [self._to_grid(a, rec["width"], rec["height"]) for a in sample["gold_action"]]

    def _to_grid(self, a: dict, width: int, height: int) -> dict:
        a = dict(a)
        if "coordinate" in a:
            x, y = a["coordinate"]
            a["coordinate"] = [self.reply.to_grid(x, width), self.reply.to_grid(y, height)]
        return a


def load_gui_longdep(spec: str | Path = GUI_LONGDEP_REPO, revision: str | None = None) -> GUILongDep:
    """GUI-LongDep from the Hub (downloaded once, about 1.2 GB) or from a local folder."""
    root = resolve_dataset(spec, revision=revision)
    reply = _evocua_reply_module(root)
    scorer = _load_file("gui_longdep_score", root / "score.py")
    records = {}
    for t in _read_jsonl(root / "data/trajectories.jsonl"):
        w, h = t["width"], t["height"]
        records[t["traj_id"]] = {
            "id": t["traj_id"], "source": t["source"], "instruction": t["instruction"],
            "width": w, "height": h, "n_steps": len(t["steps"]),
            "steps": [{"screenshot": s["image"], "reply": reply.build_reply(s, w, h)}
                      for s in t["steps"]],
        }
    samples = []
    for s in _read_jsonl(root / "data/test.jsonl"):
        ctx = int(s.get("prompt_tokens", 0))
        samples.append({**s, "ctx": ctx, "bin": ctx_bin(ctx) if ctx else None})
    return GUILongDep(root=root, samples=samples, records=records, scorer=scorer, reply=reply)
