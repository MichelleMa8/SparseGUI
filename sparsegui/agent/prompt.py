"""Rebuild offline, token for token, the prompt the EvoCUA agent sends at each step.

`EvoCUASequenceBuilder` produces the model inputs of a step (with per-screenshot caching)
and, for full-history prompts, the incremental segment from one step to the next.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from . import evocua
from .chat_inputs import decode_image, openai_to_hf_inputs

# Full history (the default, ``history_n=None``) keeps every past step with its screenshot;
# an integer ``history_n`` keeps only the last ``history_n`` steps.
FULL_HISTORY_N = 100


@dataclass
class EvoCUATrajectory:
    """Instruction, per-step screenshots and replies of a trajectory (step t uses
    ``replies[:t]``)."""

    instruction: str
    screenshots: Sequence[str | Path]
    replies: Sequence[str]
    actions: Sequence[str] | None = None
    traj_id: str | None = None

    def __len__(self) -> int:
        return len(self.screenshots)


def _check_step(traj: EvoCUATrajectory, step: int) -> None:
    if not 0 <= step < len(traj.screenshots):
        raise IndexError(f"step {step} out of range for {len(traj.screenshots)} screenshots "
                         f"(traj {traj.traj_id})")
    if len(traj.replies) < step:
        raise ValueError(f"step {step} needs {step} previous replies, "
                         f"trajectory has {len(traj.replies)} (traj {traj.traj_id})")


def _resolve_history_n(history_n: int | None, step: int) -> int:
    if history_n is None:  # "full history", whatever the trajectory length
        return max(step, FULL_HISTORY_N)
    if history_n < 0:
        raise ValueError("history_n must be >= 0")
    return history_n


@dataclass
class _Screenshot:
    b64: str
    width: int   # processed (smart_resize) size the agent reports
    height: int


@dataclass
class _ImageFeatures:
    pixel_values: Any        # torch.Tensor [n_patches, patch_dim]
    image_grid_thw: Any      # torch.Tensor [1, 3]
    replacement: str         # expanded placeholder text for this image


@dataclass
class StepIncrement:
    """The new segment from step t-1 to step t: where to rewind the cache (``start``) and
    the inputs to prefill after it."""

    inputs: dict
    prev_len: int
    base_len: int
    common_len: int
    start: int
    input_ids: Any
    attention_mask: Any
    mm_token_type_ids: Any | None
    pixel_values: Any
    image_grid_thw: Any

    @property
    def new_len(self) -> int:
        return int(self.input_ids.shape[1])


class EvoCUASequenceBuilder:
    """Builds EvoCUA agent prompts for trajectories, caching per-screenshot work."""

    def __init__(self, processor=None, *, coordinate_type: str = "relative",
                 resize_factor: int | None = None, system_prompt: str | None = None,
                 max_cached_images: int | None = 512) -> None:
        self.processor = processor
        self.coordinate_type = coordinate_type
        self.resize_factor = resize_factor or evocua.RESIZE_FACTOR
        self.system_prompt_override = system_prompt
        self.max_cached_images = max_cached_images
        self._shots: OrderedDict[str, _Screenshot] = OrderedDict()
        self._feats: OrderedDict[str, _ImageFeatures] = OrderedDict()
        self._gen_prompt_len: int | None = None

    # ------------------------------------------------------------ caching
    def _lru_put(self, cache: OrderedDict, key: str, value) -> None:
        cache[key] = value
        if self.max_cached_images is not None:
            while len(cache) > self.max_cached_images:
                cache.popitem(last=False)

    def screenshot(self, path: str | Path) -> _Screenshot:
        """The agent's processed screenshot (base64 PNG + processed size), cached."""
        key = str(path)
        hit = self._shots.get(key)
        if hit is not None:
            self._shots.move_to_end(key)
            return hit
        raw = Path(path).read_bytes()
        b64, w, h = evocua.process_image(raw, factor=self.resize_factor)
        shot = _Screenshot(b64, w, h)
        self._lru_put(self._shots, key, shot)
        return shot

    def image_features(self, path: str | Path) -> _ImageFeatures:
        """Processor output for one screenshot, exactly as the server computes it."""
        key = str(path)
        hit = self._feats.get(key)
        if hit is not None:
            self._feats.move_to_end(key)
            return hit
        proc = self._require_processor()
        img = decode_image(self.screenshot(path).b64)      # base64 PNG -> RGB PIL
        out = proc(images=[img], return_tensors="pt")
        feats = _ImageFeatures(out["pixel_values"], out["image_grid_thw"],
                               proc.replace_image_token(out, image_idx=0))
        self._lru_put(self._feats, key, feats)
        return feats

    def clear_cache(self) -> None:
        self._shots.clear()
        self._feats.clear()

    def _require_processor(self):
        if self.processor is None:
            raise ValueError("this builder has no processor")
        return self.processor

    # ------------------------------------------------------------ messages
    def system_prompt(self, current: _Screenshot) -> str:
        if self.system_prompt_override is not None:
            return self.system_prompt_override
        return evocua.build_system_prompt(self.coordinate_type, current.width, current.height)

    def build_messages(self, traj: EvoCUATrajectory, step: int,
                       history_n: int | None = None) -> list[dict]:
        """OpenAI-format messages the agent sends at ``step`` (0-based).

        ``history_n=None`` (default) means full history. Images are ``image_url`` items with the
        agent's base64 PNG data URL, i.e. the exact request body.
        """
        _check_step(traj, step)
        shots = [self.screenshot(p) for p in traj.screenshots[: step + 1]]
        actions = None if traj.actions is None else list(traj.actions[:step])
        return evocua.build_messages(
            traj.instruction, [s.b64 for s in shots], list(traj.replies[:step]),
            _resolve_history_n(history_n, step), actions=actions,
            system_prompt=self.system_prompt(shots[-1]))

    # ------------------------------------------------------------ model inputs
    def build_hf_inputs(self, traj: EvoCUATrajectory, step: int,
                        history_n: int | None = None, *,
                        reference: bool = False) -> dict:
        """Model inputs for the prompt of ``step``: a dict of ``[1, ...]`` tensors
        (``input_ids``, ``attention_mask``, ``pixel_values``, ``image_grid_thw``,
        ``mm_token_type_ids``). ``reference=True`` runs the uncached server path."""
        messages = self.build_messages(traj, step, history_n)
        proc = self._require_processor()
        if reference:
            return dict(openai_to_hf_inputs(proc, messages))
        # Map each image item back to its screenshot path (identical bytes give
        # identical features, so a duplicate screenshot may map to either path).
        by_b64 = {}
        for p in traj.screenshots[: step + 1]:
            by_b64.setdefault(self.screenshot(p).b64, p)
        return self._assemble(messages, by_b64)

    def _assemble(self, messages: list[dict], by_b64: dict[str, str | Path]) -> dict:
        import torch

        proc = self._require_processor()
        placeholders, image_paths = [], []
        for m in messages:
            parts = []
            for c in m["content"]:
                if c["type"] == "text":
                    parts.append({"type": "text", "text": c["text"]})
                elif c["type"] == "image_url":
                    url = c["image_url"]["url"]
                    image_paths.append(by_b64[url.split(",", 1)[1]])
                    parts.append({"type": "image"})
                else:
                    raise ValueError(f"unexpected content item {c['type']!r}")
            placeholders.append({"role": m["role"], "content": parts})

        text = proc.apply_chat_template(placeholders, tokenize=False, add_generation_prompt=True)
        feats = [self.image_features(p) for p in image_paths]
        expanded, _ = proc.get_text_with_replacements(
            [text], images_replacements=[f.replacement for f in feats])
        kwargs = {}
        bos = proc.tokenizer.bos_token
        if bos is not None and text.startswith(bos):  # as apply_chat_template does
            kwargs["add_special_tokens"] = False
        out = dict(proc(text=expanded, return_tensors="pt", **kwargs))
        if feats:
            out["pixel_values"] = torch.cat([f.pixel_values for f in feats], dim=0)
            out["image_grid_thw"] = torch.cat([f.image_grid_thw for f in feats], dim=0)
        return out

    # ------------------------------------------------------------ increments
    def generation_prompt_len(self) -> int:
        """Token length G of the template's generation prompt."""
        if self._gen_prompt_len is None:
            proc = self._require_processor()
            conv = [{"role": "user", "content": [{"type": "text", "text": "x"}]}]
            ids = {g: proc.tokenizer(
                proc.apply_chat_template(conv, tokenize=False, add_generation_prompt=g),
                add_special_tokens=False)["input_ids"] for g in (False, True)}
            n = len(ids[False])
            if ids[True][:n] != ids[False]:
                raise ValueError("generation prompt does not extend the rendered "
                                 "conversation on the token level")
            self._gen_prompt_len = len(ids[True]) - n
        return self._gen_prompt_len

    def build_increment(self, traj: EvoCUATrajectory, step: int,
                        history_n: int | None = None, *,
                        prev_inputs: dict | None = None,
                        inputs: dict | None = None) -> StepIncrement:
        """Incremental piece from step ``step - 1`` to ``step`` (full history).

        Asserts the prefix property and that the new span holds
        exactly one image, the screenshot of ``step``. ``prev_inputs`` / ``inputs`` may
        be passed to avoid rebuilding them.
        """
        if step < 1:
            raise ValueError("an increment needs step >= 1")
        hn = _resolve_history_n(history_n, step)
        if hn < step:
            raise ValueError(f"history_n={hn} < step={step}: truncated history is not "
                             "append-only, there is no increment")
        proc = self._require_processor()
        if prev_inputs is None:
            prev_inputs = self.build_hf_inputs(traj, step - 1, hn)
        if inputs is None:
            inputs = self.build_hf_inputs(traj, step, hn)
        prev_ids = prev_inputs["input_ids"][0]
        ids = inputs["input_ids"][0]
        prev_len = int(prev_ids.shape[0])
        base_len = prev_len - self.generation_prompt_len()
        if ids.shape[0] < base_len or not bool((ids[:base_len] == prev_ids[:base_len]).all()):
            raise AssertionError(
                f"prefix property violated at step {step} (traj {traj.traj_id}): "
                f"prompt_{step - 1} without its generation prompt is not a prefix "
                f"of prompt_{step}")
        n = min(prev_len, int(ids.shape[0]))
        neq = (ids[:n] != prev_ids[:n]).nonzero()
        common_len = int(neq[0, 0]) if neq.numel() else n
        start = min(common_len, prev_len - 1)

        grid_prev = prev_inputs["image_grid_thw"]
        grid = inputs["image_grid_thw"]
        n_prev_img = int(grid_prev.shape[0])
        if int(grid.shape[0]) != n_prev_img + 1 or not bool((grid[:n_prev_img] == grid_prev).all()):
            raise AssertionError(f"step {step} should add exactly one image to step {step - 1}")
        vs = proc.tokenizer.convert_tokens_to_ids("<|vision_start|>")
        new_ids = inputs["input_ids"][:, start:]
        n_vs = int((new_ids == vs).sum())
        n_img_tok = int((new_ids == proc.image_token_id).sum())
        merge = proc.image_processor.merge_size ** 2
        if n_vs != 1 or n_img_tok != int(grid[-1].prod()) // merge:
            raise AssertionError(f"new span of step {step} must contain exactly one image "
                                 f"(found {n_vs} vision starts, {n_img_tok} image tokens)")
        n_patch_prev = int(grid_prev.prod(dim=1).sum())
        mm = inputs.get("mm_token_type_ids")
        return StepIncrement(
            inputs=inputs, prev_len=prev_len, base_len=base_len, common_len=common_len,
            start=start, input_ids=new_ids, attention_mask=inputs["attention_mask"][:, start:],
            mm_token_type_ids=None if mm is None else mm[:, start:],
            pixel_values=inputs["pixel_values"][n_patch_prev:],
            image_grid_thw=grid[n_prev_img:])

    def iter_full_history(self, traj: EvoCUATrajectory, steps: Sequence[int] | None = None,
                          history_n: int | None = None):
        """Yield ``(step, inputs, increment)`` in trajectory order; ``increment`` is
        ``None`` at the first step. Each step's inputs are reused as the next step's
        ``prev_inputs``."""
        steps = range(len(traj.screenshots)) if steps is None else steps
        prev = prev_step = None
        for t in steps:
            inputs = self.build_hf_inputs(traj, t, history_n)
            inc = None
            if prev is not None and prev_step == t - 1:
                inc = self.build_increment(traj, t, history_n, prev_inputs=prev, inputs=inputs)
            yield t, inputs, inc
            prev, prev_step = inputs, t
