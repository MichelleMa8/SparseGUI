"""OpenAI chat messages -> model inputs, shared by the server and offline tools."""
from __future__ import annotations

import base64
import io
import time

from PIL import Image


class ImageStats:
    """Counts and times the base64 -> PIL decoding of one request."""

    def __init__(self) -> None:
        self.n = 0
        self.bytes = 0
        self.ms = 0.0


def decode_image(url: str, stats: ImageStats | None = None) -> Image.Image:
    """Decode a (data-URL or bare) base64 image the way the server does: RGB PIL."""
    t0 = time.perf_counter()
    if url.startswith("data:"):
        url = url.split(",", 1)[1]
    raw = base64.b64decode(url)
    img = Image.open(io.BytesIO(raw)).convert("RGB")
    if stats is not None:
        stats.n += 1
        stats.bytes += len(raw)
        stats.ms += (time.perf_counter() - t0) * 1e3
    return img


def to_hf_messages(messages: list, stats: ImageStats | None = None) -> list:
    """Translate the OpenAI content array into the transformers chat template format."""
    out = []
    for m in messages:
        content = m.get("content")
        if isinstance(content, str):
            out.append({"role": m["role"], "content": [{"type": "text", "text": content}]})
            continue
        parts = []
        for c in content or []:
            ctype = c.get("type")
            if ctype == "text":
                parts.append({"type": "text", "text": c["text"]})
            elif ctype == "image_url":
                url = c["image_url"]["url"] if isinstance(c["image_url"], dict) else c["image_url"]
                parts.append({"type": "image", "image": decode_image(url, stats)})
            elif ctype == "image":
                parts.append({"type": "image", "image": decode_image(c["image"], stats)})
        out.append({"role": m["role"], "content": parts})
    return out


def render_hf_inputs(processor, hf_messages: list):
    """Chat template + processor exactly as the server applies them to a request.

    Returns the processor's `BatchFeature` (batch size 1, torch tensors):
    `input_ids`, `attention_mask`, `pixel_values`, `image_grid_thw` and, for
    Qwen3-VL processors, `mm_token_type_ids`.
    """
    return processor.apply_chat_template(
        hf_messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )


def openai_to_hf_inputs(processor, messages: list, stats: ImageStats | None = None):
    """Full server-side path for one OpenAI `messages` list."""
    return render_hf_inputs(processor, to_hf_messages(messages, stats))
