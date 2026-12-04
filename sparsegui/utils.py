"""Small helpers shared by the library and the scripts."""

from __future__ import annotations

import os
import time
from pathlib import Path

import torch
import torch.distributed as dist

GiB = 1024 ** 3


class Timer:
    """CUDA events + synchronize on GPU, ``perf_counter`` on CPU. ``stop()`` -> ms."""

    def __init__(self, cuda: bool):
        self.cuda = cuda
        if cuda:
            torch.cuda.synchronize()
            self.s = torch.cuda.Event(enable_timing=True)
            self.e = torch.cuda.Event(enable_timing=True)
            self.s.record()
        self.t0 = time.perf_counter()

    def stop(self) -> float:
        if self.cuda:
            self.e.record()
            torch.cuda.synchronize()
            return float(self.s.elapsed_time(self.e))
        return (time.perf_counter() - self.t0) * 1e3


def to_device(x: dict, device, dtype) -> dict:
    """Tensors of ``x`` on ``device``; floating-point ones cast to ``dtype``."""
    out = {}
    for k, v in x.items():
        if torch.is_tensor(v):
            out[k] = v.to(device, dtype=dtype) if v.is_floating_point() else v.to(device)
    return out


def eos_ids(model) -> list[int]:
    """End-of-sequence token ids of a model (generation config first)."""
    eos = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    if eos is None:
        eos = getattr(model.config, "eos_token_id", None)
    if eos is None:
        return []
    return [int(eos)] if isinstance(eos, int) else [int(e) for e in eos]


# --------------------------------------------------------------------------- #
# torch.distributed (data-parallel training / evaluation launched by torchrun)
# --------------------------------------------------------------------------- #
def dist_setup() -> tuple[int, int, int]:
    """``(rank, world, local_rank)``; initialises NCCL when launched by torchrun."""
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        local = int(os.environ.get("LOCAL_RANK", 0))
        torch.cuda.set_device(local)
        dist.init_process_group("nccl")
        return dist.get_rank(), dist.get_world_size(), local
    return 0, 1, 0


def is_dist() -> bool:
    return dist.is_available() and dist.is_initialized()


def all_gather_list(items: list) -> list:
    """Concatenation of every rank's ``items`` (pickled); a copy without torchrun."""
    if not is_dist():
        return list(items)
    out = [None] * dist.get_world_size()
    dist.all_gather_object(out, items)
    return [x for part in out for x in part]


def yaml_defaults(parser, path) -> None:
    """Use a YAML file's entries as ``parser``'s defaults (the command line still wins).
    Keys are option names (dashes or underscores); an unknown key is an error."""
    import yaml

    cfg = yaml.safe_load(Path(path).read_text()) or {}
    cfg = {str(k).replace("-", "_"): v for k, v in cfg.items()}
    known = {a.dest for a in parser._actions}
    unknown = sorted(set(cfg) - known)
    if unknown:
        parser.error(f"{path}: unknown option(s) {', '.join(unknown)}")
    parser.set_defaults(**cfg)
