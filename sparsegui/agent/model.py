"""Load the EvoCUA backbone (a Qwen3-VL checkpoint)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration


def load_model(
    model_path: str | Path,
    attn_implementation: str = "flash_attention_2",
    dtype: torch.dtype = torch.bfloat16,
    device_map: str | dict | None = "auto",
    patch_embed_fix: bool = True,
    verbose: bool = True,
) -> tuple[Qwen3VLForConditionalGeneration, Any]:
    """``(model, processor)`` of a local directory or a Hugging Face model id.

    ``patch_embed_fix`` (default on) replaces the vision tower's Conv3d patch embedding
    by the equivalent Linear (`fix_vision_patch_embed`).
    """
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        str(model_path),
        dtype=dtype,
        attn_implementation=attn_implementation,
        device_map=device_map,
    ).eval()
    # EvoCUA ships text_config.use_cache = false (a training leftover). generate() still
    # caches, but a bare forward() would silently return no past_key_values, which breaks
    # prefix caching. Force it on.
    for cfg in (model.config, getattr(model.config, "text_config", None)):
        if cfg is not None and getattr(cfg, "use_cache", True) is False:
            cfg.use_cache = True
    if patch_embed_fix:
        fix_vision_patch_embed(model, verbose=verbose)
    processor = AutoProcessor.from_pretrained(str(model_path))
    return model, processor


def fix_vision_patch_embed(model, verbose: bool = True) -> bool:
    """Replace the vision tower's patch-embedding Conv3d with an equivalent, much faster
    Linear (same outputs up to bf16 rounding). Returns whether the patch was applied."""
    try:
        pe = model.model.visual.patch_embed
        conv = pe.proj
    except AttributeError:
        if verbose:
            print("[patch] visual.patch_embed.proj not found, skipping")
        return False
    if not isinstance(conv, torch.nn.Conv3d):
        if verbose:
            print(f"[patch] patch_embed.proj is not a Conv3d ({type(conv).__name__}), skipping")
        return False
    # kernel_size == stride, otherwise this is not an independent per-patch projection
    if tuple(conv.kernel_size) != tuple(conv.stride):
        if verbose:
            print(f"[patch] kernel_size {conv.kernel_size} != stride {conv.stride}, skipping")
        return False
    if conv.padding != (0, 0, 0) or conv.dilation != (1, 1, 1) or conv.groups != 1:
        if verbose:
            print("[patch] conv has padding/dilation/groups, skipping")
        return False

    in_features = conv.weight.shape[1:].numel()             # C*T*H*W = 1536

    def forward(hidden_states: torch.Tensor) -> torch.Tensor:
        # Read the weight on every call (not captured at patch time), so a later
        # .to(device) / .half() of the model is honoured. conv.weight is contiguous,
        # so flatten(1) is a view.
        w = conv.weight.flatten(1)
        x = hidden_states.reshape(-1, in_features).to(w.dtype)
        return F.linear(x, w, conv.bias)

    pe.forward = forward
    if verbose:
        print(f"[patch] vision patch_embed: Conv3d -> Linear ({in_features} -> {conv.out_channels})")
    return True
