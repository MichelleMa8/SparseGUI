"""Prefix-cached prefill and the transformers reference decode.

`SharedPrefixDecoder` prefills a prompt once and, for the next step of the same
trajectory, prefills only the new part (`extend` / `advance`).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from sparsegui.utils import Timer


@dataclass
class Generation:
    variant: str
    token_ids: list[int]
    text: str
    n_tokens: int
    truncated: bool
    decode_ms: float


def image_span_starts(mm_row: torch.Tensor) -> torch.Tensor:
    """Start indices of the image spans (runs of ``mm_token_type_ids == 1``) in one row."""
    is_img = mm_row == 1
    prev = torch.zeros_like(is_img)
    prev[1:] = is_img[:-1]
    return (is_img & ~prev).nonzero().flatten()


class SharedPrefixDecoder:
    """Dense prefill of ``prompt[:-1]``; greedy transformers decoding on top of it."""

    def __init__(self, model, eos_ids, max_new_tokens: int):
        self.model = model
        self.eos = set(int(e) for e in eos_ids)
        self.max_new_tokens = int(max_new_tokens)
        self.cache = None
        self.prefix_len = 0
        self.last_token = None
        self.prompt_ids = None          # [1, P] input_ids of the prompt now in the cache
        self.last_extend: dict | None = None

    @torch.inference_mode()
    def prefill(self, inputs: dict, cache=None) -> float:
        """Dense prefill of all but the last prompt token into ``cache`` (reset first;
        default a fresh ``DynamicCache``). Returns ms."""
        from transformers import DynamicCache

        ids = inputs["input_ids"]
        if ids.shape[0] != 1:
            raise ValueError("batch size 1 only")
        pre = dict(inputs)
        pre["input_ids"] = ids[:, :-1]
        if "attention_mask" in inputs:
            pre["attention_mask"] = inputs["attention_mask"][:, :-1]
        pre["mm_token_type_ids"] = inputs["mm_token_type_ids"][:, :-1]
        self.model.model.rope_deltas = None        # never reuse the previous prompt's
        if cache is None:
            cache = DynamicCache(config=self.model.config)
        else:
            cache.reset()
        self.cache = cache
        t = Timer(ids.is_cuda)
        self.model(**pre, past_key_values=self.cache, use_cache=True, logits_to_keep=1)
        self.prefix_len = int(ids.shape[1] - 1)
        self.last_token = ids[:, -1:]
        self.prompt_ids = ids
        self.last_extend = None
        if self.cache.get_seq_length() != self.prefix_len:
            raise AssertionError("prefill cache length mismatch")
        return t.stop()

    @torch.inference_mode()
    def extend(self, inputs_t: dict, prev_len: int | None = None,
               start: int | None = None) -> float:
        """Incremental prefill of step t's full prompt on top of step t-1's cache; only the new
        part is computed. Returns ms."""
        if self.cache is None or self.prompt_ids is None:
            raise RuntimeError("prefill() first")
        ids = inputs_t["input_ids"]
        if ids.shape[0] != 1:
            raise ValueError("batch size 1 only")
        prev = self.prompt_ids
        prev_len = int(prev.shape[1]) if prev_len is None else int(prev_len)
        if prev_len != prev.shape[1] or self.prefix_len != prev_len - 1:
            raise ValueError(f"prev_len {prev_len} does not match the cached prompt "
                             f"({prev.shape[1]} tokens, {self.prefix_len} cached)")
        P = int(ids.shape[1])
        if P <= prev_len:
            raise ValueError(f"step prompt ({P}) is not longer than the previous one ({prev_len})")

        t = Timer(ids.is_cuda)       # includes the position / image bookkeeping below
        n = prev_len - 1
        a, b = prev[0, :n].to(ids.device), ids[0, :n]
        diff = (a != b).nonzero()
        lcp_start = int(diff[0, 0]) if diff.numel() else n
        if start is None:
            start = lcp_start
        else:
            start = int(start)
            if not 0 <= start <= n:
                raise ValueError(f"start {start} outside [0, P_(t-1) - 1 = {n}]")
            if start > lcp_start:
                raise ValueError(f"start {start} is past the common prefix {lcp_start}: the "
                                 f"cache would keep tokens that are not in prompt_t")
        info = self._prefill_from(inputs_t, start)
        ms = t.stop()
        self.last_extend = dict(start=start, lcp_start=lcp_start, prev_len=prev_len, **info)
        return ms

    @torch.inference_mode()
    def advance(self, inputs_t: dict, start: int) -> float:
        """Prefill ``prompt_t[start:-1]`` on top of a cache already holding ``prompt_t[:start]``.
        Returns ms."""
        if self.cache is None:
            raise RuntimeError("prefill() first")
        ids = inputs_t["input_ids"]
        if ids.shape[0] != 1:
            raise ValueError("batch size 1 only")
        start = int(start)
        P = int(ids.shape[1])
        have = min(layer.get_seq_length() for layer in self.cache.layers)
        if not 0 <= start <= min(have, P - 1):
            raise ValueError(f"start {start} outside [0, min(cached {have}, P - 1 = {P - 1})]")
        t = Timer(ids.is_cuda)
        info = self._prefill_from(inputs_t, start)
        ms = t.stop()
        self.last_extend = dict(start=start, lcp_start=None, prev_len=None, **info)
        return ms

    def _prefill_from(self, inputs_t: dict, start: int) -> dict:
        """Rewind to ``start`` and prefill ``prompt_t[start:-1]`` (rules 3-6)."""
        ids = inputs_t["input_ids"]
        mm = inputs_t["mm_token_type_ids"]
        P = int(ids.shape[1])
        mm_row = mm[0]
        if start < P - 1 and int(mm_row[start]) != 0:
            raise ValueError(f"rewind point {start} falls inside an image span")

        # rule 4: positions of the full sequence, sliced to the new segment
        grid = inputs_t.get("image_grid_thw")
        pos, deltas = self.model.model.get_rope_index(
            input_ids=ids, mm_token_type_ids=mm, image_grid_thw=grid)
        seg = slice(start, P - 1)
        position_ids = pos[:, :, seg]

        # rule 3: images that start inside the new segment
        img_starts = image_span_starts(mm_row)
        n_old = int((img_starts < start).sum())
        kw = {}
        if grid is not None and len(img_starts) > n_old:
            new_grid = grid[n_old:]
            pv = inputs_t.get("pixel_values")
            if pv is None:
                raise ValueError("the new segment has images but no pixel_values were given")
            per_img = grid.prod(-1)
            n_all, n_new = int(per_img.sum()), int(per_img[n_old:].sum())
            if pv.shape[0] == n_all:
                pv = pv[n_all - n_new:]
            elif pv.shape[0] != n_new:
                raise ValueError(f"pixel_values has {pv.shape[0]} rows; expected {n_all} "
                                 f"(all images) or {n_new} (new images)")
            kw = dict(pixel_values=pv, image_grid_thw=new_grid)
        if len(img_starts) != (0 if grid is None else len(grid)):
            raise ValueError("image spans in input_ids and image_grid_thw disagree")

        self.rewind(start)                                      # rule 6
        if start < P - 1:
            self.model(input_ids=ids[:, seg], mm_token_type_ids=mm[:, seg],
                       position_ids=position_ids, past_key_values=self.cache,
                       use_cache=True, logits_to_keep=1, **kw)
        self.model.model.rope_deltas = deltas                   # rule 4
        self.prefix_len = P - 1
        self.last_token = ids[:, -1:]
        self.prompt_ids = ids
        if any(layer.get_seq_length() != self.prefix_len for layer in self.cache.layers):
            raise AssertionError("extend cache length mismatch")
        return dict(prompt_len=P, n_new_tokens=P - 1 - start,
                    n_new_images=len(img_starts) - n_old)

    def rewind(self, target: int | None = None) -> None:
        """Drop cached tokens beyond ``target`` (default: the shared prefix).

        Layer by layer: an exception raised inside a forward leaves the layers before it
        one token longer than the rest, and a single cache-wide crop would then cut the
        other layers into the prefix.
        """
        target = self.prefix_len if target is None else int(target)
        for layer in self.cache.layers:
            extra = layer.get_seq_length() - target
            if extra > 0:
                layer.crop(-extra)
        if any(layer.get_seq_length() != target for layer in self.cache.layers):
            raise AssertionError("cache rewind failed")

    @torch.inference_mode()
    def step(self, token: torch.Tensor):
        out = self.model(input_ids=token, past_key_values=self.cache, use_cache=True)
        return out.logits[:, -1, :]

    @torch.inference_mode()
    def generate(self, tokenizer=None, max_new_tokens: int | None = None) -> Generation:
        """Greedy dense decode with the transformers forward (the reference path)."""
        if self.cache is None:
            raise RuntimeError("prefill() first")
        n_max = self.max_new_tokens if max_new_tokens is None else int(max_new_tokens)
        self.rewind()
        token = self.last_token
        out_ids: list[int] = []
        t = Timer(token.is_cuda)
        for _ in range(n_max):
            logits = self.step(token)
            nxt = int(logits[0].argmax())
            out_ids.append(nxt)
            if nxt in self.eos:
                break
            token = torch.tensor([[nxt]], device=token.device)
        ms = t.stop()
        self.rewind()
        truncated = bool(out_ids and out_ids[-1] not in self.eos)
        text = tokenizer.decode(out_ids, skip_special_tokens=True) if tokenizer else ""
        return Generation(variant="dense-hf", token_ids=out_ids, text=text,
                          n_tokens=len(out_ids), truncated=truncated, decode_ms=ms)


def prefill_in_chunks(dec: SharedPrefixDecoder, inputs: dict, start: int, chunk: int,
                      cache=None, first_image: int = 0) -> float:
    """Prefill ``prompt[start:-1]`` in pieces of about ``chunk`` tokens to bound activation
    memory. Returns ms."""
    ids = inputs["input_ids"]
    P = int(ids.shape[1])
    mm = inputs["mm_token_type_ids"]
    mm_row = mm[0].tolist()
    cuts, target = [], start + chunk
    while chunk > 0 and target < P - 1:
        c = target
        while c < P - 1 and mm_row[c] != 0:
            c += 1
        if c >= P - 1:
            break
        cuts.append(c)
        target = c + chunk
    if not cuts:
        return dec.prefill(inputs, cache=cache) if start == 0 else dec.advance(inputs, start)

    grid = inputs.get("image_grid_thw")
    pv = inputs.get("pixel_values")
    per_img = grid.prod(-1).tolist() if grid is not None else []
    spans = [i for i in range(P) if mm_row[i] == 1 and (i == 0 or mm_row[i - 1] != 1)]
    offs = [0]
    for n in per_img[first_image:]:
        offs.append(offs[-1] + int(n))

    def prefix(n: int, lo: int) -> dict:
        """Prompt ``[:n]`` with the pixels of the images starting in ``[lo, n)``."""
        k = sum(1 for s in spans if s < n)
        j = sum(1 for s in spans if s < lo)
        d = {"input_ids": ids[:, :n], "mm_token_type_ids": mm[:, :n]}
        if "attention_mask" in inputs:
            d["attention_mask"] = inputs["attention_mask"][:, :n]
        if k:
            d["image_grid_thw"] = grid[:k]
            if k > j:
                if j < first_image:
                    raise ValueError(f"image {j} is needed but pixel_values start at "
                                     f"image {first_image}")
                d["pixel_values"] = pv[offs[j - first_image]:offs[k - first_image]].to(ids.device)
        return d

    if start == 0:
        ms = dec.prefill(prefix(cuts[0] + 1, 0), cache=cache)
    else:
        ms = dec.advance(prefix(cuts[0] + 1, start), start)
    for a, c in zip(cuts, cuts[1:] + [P - 1]):
        ms += dec.extend(prefix(c + 1, a), int(dec.prompt_ids.shape[1]))
    if dec.prefix_len != P - 1:
        raise AssertionError("chunked prefill length mismatch")
    return ms
