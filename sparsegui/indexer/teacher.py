"""Dense decode-time teacher for Indexer training.

Captures the model's decoding queries during its own greedy reply and rebuilds, layer by
layer, the dense attention the Indexer is trained to match. `TeacherRunner` runs this
over a trajectory for training and evaluation.
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass

import torch

from sparsegui.utils import GiB, Timer

SUM_TOLERANCE = 1e-3
# Element budget of one float32 scores block [n_rep, rows, L]: 2^26 floats = 256 MiB.
BLOCK_ELEMS = 1 << 26


def attention_modules(model) -> dict[int, torch.nn.Module]:
    """Decoder self-attention modules keyed by layer index.

    Duck-typed (``layer_idx`` + ``q_proj`` + ``num_key_value_groups``); the Qwen3-VL
    vision attention has a fused ``qkv`` and no ``layer_idx``, so it is skipped.
    """
    found: dict[int, torch.nn.Module] = {}
    for m in model.modules():
        if (getattr(m, "layer_idx", None) is not None and hasattr(m, "q_proj")
                and hasattr(m, "num_key_value_groups")):
            if m.layer_idx in found:
                raise RuntimeError(f"two attention modules claim layer {m.layer_idx}")
            found[int(m.layer_idx)] = m
    if not found:
        raise RuntimeError("no decoder self-attention modules found")
    return found


# --------------------------------------------------------------------------- #
# capture
# --------------------------------------------------------------------------- #
class DecodeQueryCapture:
    """Record the post-RoPE query of every decode attention call, without changing the
    model's outputs."""

    def __init__(self, model):
        self.model = model
        self.modules = attention_modules(model)
        self._layer_of = {id(m): i for i, m in self.modules.items()}
        first = next(iter(self.modules.values()))
        self.impl = first.config._attn_implementation
        mod = sys.modules[type(first).__module__]
        self._registry = mod.ALL_ATTENTION_FUNCTIONS
        self._eager = mod.eager_attention_forward
        self.n_layers = len(self.modules)
        self.n_rep = int(first.num_key_value_groups)
        self.armed = False
        self.scaling: float | None = None
        self._q: dict[int, list[torch.Tensor]] = {}
        self._installed = False

    def arm(self) -> None:
        self._q = {i: [] for i in self.modules}
        self.armed = True

    def disarm(self) -> None:
        self.armed = False

    @property
    def n_queries(self) -> int:
        counts = {len(v) for v in self._q.values()}
        if len(counts) > 1:
            raise RuntimeError(f"layers captured different numbers of queries: {sorted(counts)}")
        return counts.pop() if counts else 0

    def queries(self, layer: int) -> torch.Tensor:
        """[Hq, T, D] in the kernel's dtype (a fresh tensor, usable by autograd)."""
        qs = self._q[layer]
        with torch.inference_mode(False):
            return torch.stack(qs, dim=1).clone()

    def clear(self) -> None:
        self._q = {}

    def __enter__(self) -> "DecodeQueryCapture":
        original = self._registry.get_interface(self.impl, self._eager)
        local = self._registry._local_mapping
        self._had_local = self.impl in local
        self._prev_local = local.get(self.impl)

        def wrapper(module, query, key, value, attention_mask, *args, **kwargs):
            layer = self._layer_of.get(id(module))
            if layer is not None and self.armed and query.shape[2] == 1:
                if query.shape[0] != 1:
                    raise ValueError("decode capture supports batch size 1")
                self._q[layer].append(query[0, :, 0, :].detach())
                if self.scaling is None:
                    self.scaling = float(kwargs.get("scaling", getattr(
                        module, "scaling", query.shape[-1] ** -0.5)))
            return original(module, query, key, value, attention_mask, *args, **kwargs)

        self._registry[self.impl] = wrapper
        self._installed = True
        return self

    def __exit__(self, *exc) -> None:
        local = self._registry._local_mapping
        if self._had_local:
            local[self.impl] = self._prev_local
        else:
            local.pop(self.impl, None)
        self._installed = False
        self.disarm()


@torch.no_grad()
def greedy_decode_capture(decoder, capture: DecodeQueryCapture, max_new_tokens: int):
    """Greedy reply on the decoder's current prefix, recording the decode queries.

    ``decoder`` is a `SharedPrefixDecoder` after ``prefill`` / ``extend``. Returns the
    generated token ids. The cache is left holding prompt + this turn (``P - 1 + T``
    tokens), which is what `teacher_rows` needs; call ``decoder.rewind()`` afterwards.
    """
    if not capture._installed:
        raise RuntimeError("DecodeQueryCapture is not installed; use it as a context manager")
    decoder.rewind()
    capture.arm()
    token = decoder.last_token
    out: list[int] = []
    try:
        for _ in range(int(max_new_tokens)):
            logits = decoder.step(token)
            nxt = int(logits[0].argmax())
            out.append(nxt)
            if nxt in decoder.eos:
                break
            token = torch.tensor([[nxt]], device=token.device)
    finally:
        capture.disarm()
    return out


# --------------------------------------------------------------------------- #
# teacher rows
# --------------------------------------------------------------------------- #
@dataclass
class TeacherRows:
    p_bar: torch.Tensor          # [T, P] float32, 0 outside the routed tokens, rows sum to 1
    routed_share: torch.Tensor   # [T] sum of p over the routed tokens before renormalising
    p_prompt: torch.Tensor | None = None   # [T, P] head-mean attention over the prompt


def _row_block(n_rep: int, L: int, block_elems: int) -> int:
    return max(1, int(block_elems) // max(1, n_rep * L))


@torch.no_grad()
def teacher_rows(q: torch.Tensor, key: torch.Tensor, prompt_len: int, routed: torch.Tensor,
                 scaling: float, block_elems: int = BLOCK_ELEMS, keep_prompt: bool = False,
                 check_sum: bool = True) -> TeacherRows:
    """Head-mean attention of the decode queries over the prompt, renormalised over the
    routed positions (``p_bar``)."""
    hq, T, d = q.shape
    hkv, Lk = key.shape[0], key.shape[1]
    P = int(prompt_len)
    if hq % hkv:
        raise ValueError("query heads not a multiple of kv heads")
    if Lk < P - 1 + T:
        raise ValueError(f"cache holds {Lk} keys; {T} queries after a {P}-token prompt need {P - 1 + T}")
    Lk = P - 1 + T                              # never read past the last query's own key
    n_rep = hq // hkv
    dev = q.device
    p_sum = torch.zeros(T, P, dtype=torch.float32, device=dev)
    rows_per = _row_block(n_rep, Lk, block_elems)
    qpos = torch.arange(P - 1, P - 1 + T, device=dev)
    turn_cols = torch.arange(P, Lk, device=dev)
    worst = 0.0
    for g in range(hkv):
        kg = key[g, :Lk].float()                                    # [Lk, D]
        qg = q[g * n_rep:(g + 1) * n_rep].float()                   # [n_rep, T, D]
        for a in range(0, T, rows_per):
            b = min(T, a + rows_per)
            s = torch.matmul(qg[:, a:b], kg.T)                      # [n_rep, rows, Lk]
            s.mul_(scaling)
            if Lk > P:                                              # causal part: this turn
                fut = turn_cols[None, :] > qpos[a:b, None]          # [rows, Lk - P]
                s[:, :, P:].masked_fill_(fut, float("-inf"))
            s.sub_(s.amax(dim=-1, keepdim=True)).exp_()              # softmax in place
            s.div_(s.sum(dim=-1, keepdim=True))
            if check_sum:
                worst = max(worst, float((s.sum(-1) - 1).abs().max()))
            p_sum[a:b] += s[:, :, :P].sum(0)
            del s
    if check_sum and worst > SUM_TOLERANCE:
        raise RuntimeError(f"attention rows do not sum to 1 ({worst:.2e})")
    p = p_sum.div_(hq)
    routed = routed.to(device=dev, dtype=torch.bool)
    p_r = p * routed[None, :]
    share = p_r.sum(-1)
    p_bar = p_r / share.clamp_min(1e-30)[:, None]
    return TeacherRows(p_bar=p_bar, routed_share=share, p_prompt=p if keep_prompt else None)


@torch.no_grad()
def teacher_topk(p_bar: torch.Tensor, routed: torch.Tensor, budgets) -> dict[int, torch.Tensor]:
    """Indices [T, min(B, N)] of the teacher's top-B routed tokens, per budget."""
    n = int(routed.sum())
    masked = p_bar.masked_fill(~routed.to(p_bar.device)[None, :], -1.0)
    out = {}
    for B in budgets:
        k = min(B, n)
        out[B] = torch.topk(masked, k, dim=-1, sorted=False).indices if k > 0 else None
    return out


# --------------------------------------------------------------------------- #
# one rank: model + cache + capture, one trajectory at a time
# --------------------------------------------------------------------------- #
class TeacherRunner:
    """The frozen model, KV cache and query capture of one rank; `run` trains or evaluates
    the Indexer along one trajectory."""

    def __init__(self, args, device, capacity: int, main_proc: bool = True):
        from sparsegui.agent.model import load_model
        from sparsegui.agent.prompt import EvoCUASequenceBuilder
        from sparsegui.engine.decoder import SharedPrefixDecoder
        from sparsegui.engine.kv_cache import StaticKVCache
        from sparsegui.utils import eos_ids

        self.args = args
        self.device = device
        self.model, self.proc = load_model(args.model, attn_implementation=args.prefill_attn,
                                           device_map={"": str(device)}, verbose=main_proc)
        self.model.requires_grad_(False)
        self.weights_gib = torch.cuda.memory_allocated(device) / GiB
        # Allocated once, eagerly: the KV memory is visible from the start and the
        # buffers never move.
        self.cache = StaticKVCache.from_config(self.model.config, capacity,
                                               dtype=self.model.dtype, device=device)
        self.decoder = SharedPrefixDecoder(self.model, eos_ids(self.model), args.max_new_tokens)
        self.builder = EvoCUASequenceBuilder(self.proc)
        self.capture = DecodeQueryCapture(self.model).__enter__()

    def run(self, job, indexer, resident, train: bool, budgets=(), sample_log=None) -> list[dict]:
        """Walk one trajectory; train (or evaluate) ``indexer`` on each sampled step.

        Returns per-sample records. A CUDA OOM drops the rest of the trajectory; the
        gradients of the failed sample are restored to what they were before it, so a
        partial backward never leaks into the update.
        """
        from sparsegui.data.procua import to_evocua_trajectory
        from sparsegui.data.sampling import WalkStats, walk
        from sparsegui.indexer.loss import train_sample

        a = self.args
        traj = to_evocua_trajectory(job.record, a.image_root)
        stats = WalkStats()
        out = []
        dev, dt = self.device, self.model.dtype
        t_traj = time.perf_counter()
        try:
            for t, inputs in walk(self.decoder, self.cache, self.builder, traj, job.last_step,
                                  job.steps, dev, dt, stats, prefetch=not a.no_prefetch):
                P = int(inputs["input_ids"].shape[1])
                snap = ([None if p.grad is None else p.grad.clone() for p in indexer.parameters()]
                        if train else None)
                torch.cuda.reset_peak_memory_stats(dev)
                rec = {"traj_id": job.traj_id, "step": t, "prompt_len": P,
                       "bin": job.steps[t].get("bin")}
                try:
                    tm = Timer(True)
                    reply = greedy_decode_capture(self.decoder, self.capture, a.max_new_tokens)
                    rec["decode_ms"] = tm.stop()
                    rec["reply_len"] = len(reply)
                    rec["reply_truncated"] = reply[-1] not in self.decoder.eos
                    routed = torch.from_numpy(~resident.mask(P)).to(dev)
                    tm = Timer(True)
                    res = train_sample(self.capture, self.cache, indexer, P, routed,
                                       backward=train, budgets=budgets,
                                       block_elems=a.block_elems)
                    rec["loss_ms"] = tm.stop()
                    rec.update(n_queries=res.n_queries, n_routed=res.n_routed,
                               metrics=res.metrics, teacher=res.teacher,
                               per_layer_kl=[round(x, 5) for x in res.per_layer_kl])
                    rec["ok"] = True
                except torch.cuda.OutOfMemoryError as exc:
                    rec["ok"] = False
                    rec["error"] = f"OOM: {str(exc).splitlines()[0][:200]}"
                    if train:
                        for p, g in zip(indexer.parameters(), snap):
                            p.grad = g
                    torch.cuda.empty_cache()
                except Exception as exc:                     # noqa: BLE001
                    # Recorded and skipped like an OOM, so that this rank keeps pace with
                    # the others (they would otherwise wait in all_reduce until timeout).
                    rec["ok"] = False
                    rec["error"] = f"{type(exc).__name__}: {str(exc).splitlines()[0][:200]}"
                    if train:
                        for p, g in zip(indexer.parameters(), snap):
                            p.grad = g
                finally:
                    self.capture.clear()
                    self.decoder.rewind()
                rec["peak_alloc_gib"] = torch.cuda.max_memory_allocated(dev) / GiB
                rec["walk_prefill_ms"] = stats.prefill_ms
                rec["walk_steps"] = stats.n_prefilled_steps
                rec["walk_wait_s"] = stats.wait_s
                out.append(rec)
                if sample_log is not None:
                    sample_log.write(json.dumps(rec) + "\n")
                    sample_log.flush()
                if not rec["ok"]:
                    print(f"[teacher] {rec['error']} at {job.traj_id} step {t} "
                          f"(P={P}); rest of the trajectory skipped", flush=True)
                    break
        except torch.cuda.OutOfMemoryError as exc:       # in the walk (prefill / extend)
            torch.cuda.empty_cache()
            out.append({"traj_id": job.traj_id, "ok": False, "error": f"OOM in walk: {exc}"[:300]})
        except Exception as exc:                         # noqa: BLE001  e.g. a missing image
            out.append({"traj_id": job.traj_id, "ok": False,
                        "error": f"in walk: {type(exc).__name__}: {exc}"[:300]})
        finally:
            self.builder.clear_cache()
        for r in out:
            r["traj_s"] = time.perf_counter() - t_traj
        return out


def summarize(recs: list[dict]) -> dict:
    """Means over samples of the Indexer metrics, overall and by context-length bin."""
    out = {}
    groups = {"all": recs}
    for r in recs:
        groups.setdefault(f"bin={r.get('bin')}", []).append(r)
    for g, rs in groups.items():
        out[f"{g}:n"] = len(rs)
        ms = [r["metrics"] for r in rs if r.get("metrics")]
        for k in (ms[0] if ms else {}):
            out[f"{g}:indexer:{k}"] = sum(m[k] for m in ms) / len(ms)
    return out
