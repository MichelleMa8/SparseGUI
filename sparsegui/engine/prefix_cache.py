"""Cross-step prefix reuse for full-history serving.

`SessionEngine` keeps each session's KV cache in a preallocated slot, so a request only
prefills what differs from the session's cached prompt; screenshots are preprocessed
once (`ImageFeatureCache`).
"""

from __future__ import annotations

import hashlib
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field

import torch

from sparsegui.agent.chat_inputs import ImageStats, decode_image


# --------------------------------------------------------------------------- #
# prompt inputs with cached image features
# --------------------------------------------------------------------------- #
@dataclass
class ImageFeatures:
    pixel_values: torch.Tensor          # [n_patches, patch_dim]
    image_grid_thw: torch.Tensor        # [1, 3]
    replacement: str                    # expanded placeholder text


class ImageFeatureCache:
    """LRU of processor outputs keyed by the SHA-1 of the base64 image payload."""

    def __init__(self, processor, max_items: int = 1024):
        self.processor = processor
        self.max_items = int(max_items)
        self._items: OrderedDict[str, ImageFeatures] = OrderedDict()
        self._lock = threading.Lock()
        self.hits = self.misses = 0

    @staticmethod
    def key(url: str) -> str:
        payload = url.split(",", 1)[1] if url.startswith("data:") else url
        return hashlib.sha1(payload.encode("ascii", "ignore")).hexdigest()

    def get(self, url: str, stats: ImageStats | None = None) -> tuple[str, ImageFeatures, bool]:
        """(key, features, computed now?)."""
        k = self.key(url)
        with self._lock:
            hit = self._items.get(k)
            if hit is not None:
                self._items.move_to_end(k)
                self.hits += 1
                return k, hit, False
        img = decode_image(url, stats)          # outside the lock: CPU work
        out = self.processor(images=[img], return_tensors="pt")
        feats = ImageFeatures(out["pixel_values"], out["image_grid_thw"],
                              self.processor.replace_image_token(out, image_idx=0))
        with self._lock:
            self._items[k] = feats
            self.misses += 1
            while len(self._items) > self.max_items:
                self._items.popitem(last=False)
        return k, feats, True


@dataclass
class PromptInputs:
    """Model inputs of one request (CPU tensors, batch 1) and its images."""

    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    mm_token_type_ids: torch.Tensor
    image_grid_thw: torch.Tensor | None
    image_keys: list[str]
    image_pixels: list[torch.Tensor]
    n_new_images: int = 0               # images preprocessed for this request
    image_preproc_ms: float = 0.0       # decode + processor of those images

    @property
    def prompt_len(self) -> int:
        return int(self.input_ids.shape[1])

    def as_model_inputs(self, first_image: int = 0) -> dict:
        """Dict for `SharedPrefixDecoder`; pixels of images ``first_image..`` only."""
        d = {"input_ids": self.input_ids, "attention_mask": self.attention_mask,
             "mm_token_type_ids": self.mm_token_type_ids}
        if self.image_grid_thw is not None:
            d["image_grid_thw"] = self.image_grid_thw
            px = self.image_pixels[first_image:]
            if px:
                d["pixel_values"] = torch.cat(px, dim=0)
        return d


def build_prompt_inputs(processor, messages: list, cache: ImageFeatureCache,
                        stats: ImageStats | None = None) -> PromptInputs:
    """OpenAI messages -> `PromptInputs`, identical to ``render_hf_inputs``'s ids."""
    placeholders, urls = [], []
    for m in messages:
        content = m.get("content")
        if isinstance(content, str):
            placeholders.append({"role": m["role"], "content": [{"type": "text", "text": content}]})
            continue
        parts = []
        for c in content or []:
            ctype = c.get("type")
            if ctype == "text":
                parts.append({"type": "text", "text": c["text"]})
            elif ctype in ("image_url", "image"):
                url = c["image_url"] if ctype == "image_url" else c["image"]
                urls.append(url["url"] if isinstance(url, dict) else url)
                parts.append({"type": "image"})
        placeholders.append({"role": m["role"], "content": parts})

    keys, feats, n_new, t_new = [], [], 0, 0.0
    for url in urls:
        t1 = time.perf_counter()
        k, f, new = cache.get(url, stats)
        keys.append(k)
        feats.append(f)
        if new:
            n_new += 1
            t_new += (time.perf_counter() - t1) * 1e3

    text = processor.apply_chat_template(placeholders, tokenize=False, add_generation_prompt=True)
    kwargs = {}
    bos = processor.tokenizer.bos_token
    if bos is not None and text.startswith(bos):          # as apply_chat_template does
        kwargs["add_special_tokens"] = False
    if feats:
        text, _ = processor.get_text_with_replacements(
            [text], images_replacements=[f.replacement for f in feats])
        text = text[0] if isinstance(text, list) else text
    out = processor(text=[text], return_tensors="pt", **kwargs)
    ids = out["input_ids"]
    mm = out.get("mm_token_type_ids")
    if mm is None:
        mm = (ids == processor.image_token_id).long()
    return PromptInputs(
        input_ids=ids, attention_mask=out["attention_mask"], mm_token_type_ids=mm,
        image_grid_thw=torch.cat([f.image_grid_thw for f in feats]) if feats else None,
        image_keys=keys, image_pixels=[f.pixel_values for f in feats],
        n_new_images=n_new, image_preproc_ms=t_new)


# --------------------------------------------------------------------------- #
# reusable prefix
# --------------------------------------------------------------------------- #
def image_span_starts(mm_row: torch.Tensor) -> list[int]:
    is_img = mm_row == 1
    prev = torch.zeros_like(is_img)
    prev[1:] = is_img[:-1]
    return (is_img & ~prev).nonzero().flatten().tolist()


def reusable_prefix(ids: torch.Tensor, mm: torch.Tensor, image_keys: list[str],
                    cached_ids: torch.Tensor | None, cached_keys: list[str]) -> int:
    """Rows of the cache that can be kept for prompt ``ids`` [P].

    ``cached_ids`` [Lc] are the token ids of the cached rows, ``cached_keys`` the keys of
    the images among them, in order. Returns ``start`` in [0, P - 1].
    """
    P = int(ids.shape[0])
    if cached_ids is None or cached_ids.numel() == 0:
        return 0
    n = min(int(cached_ids.shape[0]), P - 1)
    neq = (ids[:n] != cached_ids[:n].to(ids.device)).nonzero()
    start = int(neq[0, 0]) if neq.numel() else n
    spans = image_span_starts(mm)
    for j, s in enumerate(spans):
        if s >= start:
            break
        if j >= len(cached_keys) or image_keys[j] != cached_keys[j]:
            start = s                      # image j differs: re-prefill from its span
            break
    # never inside an image span: back off to the (text) token before the span
    if start < P - 1 and int(mm[start]) != 0:
        s0 = max(s for s in spans if s <= start)
        start = max(s0 - 1, 0)
    return start


# --------------------------------------------------------------------------- #
# slots and the engine
# --------------------------------------------------------------------------- #
class ContextTooLong(ValueError):
    pass


class SlotsBusy(RuntimeError):
    """Every slot holds a live session and ``evict_active`` is off."""


@dataclass
class SessionSlot:
    index: int
    cache: object
    decoder: object
    graph: object = None
    session_id: str | None = None
    cached_ids: torch.Tensor | None = None      # [P_prev - 1] ids of the cached rows
    cached_keys: list[str] = field(default_factory=list)
    last_used: float = 0.0
    n_turns: int = 0

    def clear(self) -> None:
        self.session_id = None
        self.cached_ids = None
        self.cached_keys = []
        self.n_turns = 0


class SessionEngine:
    """Fixed pool of KV slots serving full-history sessions.

    ``decode``: ``"graph"`` (CUDA-graph decoder; dense or, with ``indexer``, sparse) or
    ``"hf"`` (transformers decode, dense only, the reference).
    """

    def __init__(self, model, eos_ids, *, n_slots: int = 1, capacity: int = 160_000,
                 max_new_tokens: int = 2048, decode: str = "graph", backend: str = "flash",
                 indexer=None, resident=None, budget: int = 2048, buckets=None,
                 ttl_s: float = 3600.0, use_graph: bool = True,
                 score_dtype: torch.dtype = torch.bfloat16, evict_active: bool = True,
                 prefill_chunk: int = 0, offload: bool = False, offload_cand: int | None = None,
                 offload_ws_rows: int | None = None, offload_host_capacity: int | None = None):
        from .decoder import SharedPrefixDecoder
        from .factory import build_cache

        if decode not in ("graph", "hf"):
            raise ValueError(f"decode must be 'graph' or 'hf', not {decode!r}")
        if indexer is not None and decode != "graph":
            raise ValueError("sparse decoding runs on the CUDA-graph decoder (decode='graph')")
        self.model = model
        self.eos = [int(e) for e in eos_ids]
        self.capacity = int(capacity)
        self.max_new_tokens = int(max_new_tokens)
        self.decode = decode
        self.backend = backend
        self.indexer = indexer
        self.sparse = indexer is not None
        self.resident = resident
        self.budget = int(budget)
        self.buckets = buckets
        self.ttl_s = float(ttl_s)
        self.use_graph = bool(use_graph)          # False: the step runs eagerly
        self.score_dtype = score_dtype
        self.evict_active = bool(evict_active)
        self.prefill_chunk = int(prefill_chunk)
        self.offload = bool(offload)
        if self.offload and (indexer is None or decode != "graph"):
            raise ValueError("KV offload serves Indexer-sparse CUDA-graph decoding "
                             "(indexer, decode='graph')")
        self.offload_kw = {}
        if self.offload:
            from .offload_defaults import DEFAULT_CAND, DEFAULT_WS_ROWS
            self.offload_kw = {"cand": int(offload_cand or DEFAULT_CAND),
                               "ws_rows": int(offload_ws_rows or DEFAULT_WS_ROWS)}
        idx_dim = indexer.cfg.index_dim if indexer is not None else None
        dev = next(model.parameters()).device
        self.slots = []
        for i in range(int(n_slots)):
            cache = build_cache(model.config, self.capacity, offload=self.offload,
                                dtype=model.dtype, device=dev, indexer_dim=idx_dim,
                                indexer_dtype=score_dtype, host_capacity=offload_host_capacity)
            dec = SharedPrefixDecoder(model, self.eos, self.max_new_tokens)
            dec.cache = cache
            slot = SessionSlot(i, cache, dec)
            self.slots.append(slot)
            if self.offload:
                self._graph_decoder(slot)          # sets the cache's Indexer k_proj
        self.by_session: dict[str, SessionSlot] = {}
        self.n_evictions = 0

    # ------------------------------------------------------------------ slots
    def _choose(self, session_id: str | None) -> tuple[SessionSlot, str]:
        """The slot a request would use and its status; no side effects."""
        now = time.time()
        if session_id is not None and session_id in self.by_session:
            return self.by_session[session_id], "hit"

        def idle(s: SessionSlot) -> bool:
            return s.session_id is None or (now - s.last_used) > self.ttl_s
        slot = min(self.slots, key=lambda s: (0 if idle(s) else 1, s.last_used))
        if slot.session_id is None:
            return slot, "new"
        if not idle(slot) and not self.evict_active:
            raise SlotsBusy(f"all {len(self.slots)} slots hold live sessions")
        return slot, "evicted"

    def _bind(self, slot: SessionSlot, status: str, session_id: str | None) -> None:
        """Apply a plan's slot decision."""
        if status == "hit":
            if self.by_session.get(session_id) is not slot:
                raise RuntimeError(f"plan says hit, but session {session_id!r} is not in "
                                   f"slot {slot.index}")
            return
        if slot.session_id is not None:
            self.n_evictions += 1
            self.by_session.pop(slot.session_id, None)
        slot.clear()
        if session_id is not None:
            slot.session_id = session_id
            self.by_session[session_id] = slot

    def check_fits(self, prompt: PromptInputs, max_new_tokens: int) -> None:
        P = prompt.prompt_len
        if max_new_tokens > self.max_new_tokens:
            raise ValueError(f"max_tokens {max_new_tokens} > the engine's {self.max_new_tokens}")
        if P - 1 + self.max_new_tokens > self.capacity:
            raise ContextTooLong(f"prompt has {P} tokens; the session cache holds "
                                 f"{self.capacity} incl. {self.max_new_tokens} for the reply")

    def plan(self, prompt: PromptInputs, session_id: str | None,
             max_new_tokens: int | None = None) -> dict:
        """Slot, status and reusable prefix of a request. Raises `ContextTooLong` /
        `SlotsBusy` before anything is changed."""
        if max_new_tokens is not None:
            self.check_fits(prompt, max_new_tokens)
        slot, status = self._choose(session_id)
        start = 0
        if status == "hit":
            start = reusable_prefix(prompt.input_ids[0], prompt.mm_token_type_ids[0],
                                    prompt.image_keys, slot.cached_ids, slot.cached_keys)
        return {"slot": slot.index, "status": status, "start": start}

    def release(self, session_id: str) -> bool:
        slot = self.by_session.pop(session_id, None)
        if slot is None:
            return False
        slot.clear()
        return True

    def sessions(self) -> list[dict]:
        return [{"slot": s.index, "session_id": s.session_id, "n_turns": s.n_turns,
                 "cached_tokens": 0 if s.cached_ids is None else int(s.cached_ids.numel()),
                 "idle_s": round(time.time() - s.last_used, 1) if s.last_used else None}
                for s in self.slots]

    # ------------------------------------------------------------------ requests
    def _graph_decoder(self, slot: SessionSlot):
        if slot.graph is None:
            from .factory import build_decoder
            slot.graph = build_decoder(slot.decoder, offload=self.offload, indexer=self.indexer,
                                       resident=self.resident, backend=self.backend,
                                       budget=self.budget, buckets=self.buckets,
                                       max_new_tokens=self.max_new_tokens,
                                       score_dtype=self.score_dtype, **self.offload_kw)
        return slot.graph

    def host_bytes(self) -> int:
        """Page-locked host memory held by the slots (KV offload; 0 otherwise)."""
        if not self.offload:
            return 0
        return sum(int(s.cache.host_bytes) for s in self.slots if s.cache.host is not None)

    def close(self) -> None:
        """Unpin the host memory of offloaded slots (no-op for resident slots)."""
        if self.offload:
            for s in self.slots:
                s.cache.close()

    @torch.inference_mode()
    def run(self, prompt: PromptInputs, session_id: str | None, max_new_tokens: int):
        """Greedy reply token ids and a timing / cache record for one request."""
        from .decoder import prefill_in_chunks

        P = prompt.prompt_len
        self.check_fits(prompt, max_new_tokens)
        dev = next(self.model.parameters()).device
        t_wall = time.perf_counter()
        plan = self.plan(prompt, session_id)
        slot, status, start = self.slots[int(plan["slot"])], plan["status"], int(plan["start"])
        self._bind(slot, status, session_id)
        spans = image_span_starts(prompt.mm_token_type_ids[0])
        first_new_img = sum(1 for s in spans if s < start)
        chunked = self.prefill_chunk > 0 and P - 1 - start > self.prefill_chunk
        model_inputs = prompt.as_model_inputs(first_new_img)
        inputs = {k: v.to(dev) for k, v in model_inputs.items() if k != "pixel_values"}
        if "pixel_values" in model_inputs:
            # Cast on the host. A rebuild from scratch carries every screenshot of the
            # history (~100 x 8k patches: 5 GB in float32); the chunked prefill moves
            # each piece's pixels to the GPU only when that piece runs.
            pv = model_inputs["pixel_values"].to(self.model.dtype)
            inputs["pixel_values"] = pv if chunked else pv.to(dev)
        dec = slot.decoder
        if torch.cuda.is_available() and dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)
        try:
            if chunked:
                prefill_ms = prefill_in_chunks(dec, inputs, start, self.prefill_chunk,
                                               cache=slot.cache, first_image=first_new_img)
            elif start == 0:
                prefill_ms = dec.prefill(inputs, cache=slot.cache)
            else:
                prefill_ms = dec.advance(inputs, start)
            prepare_ms = 0.0
            if self.decode == "graph":
                gd = self._graph_decoder(slot)
                gen = gd.generate(sparse=self.sparse, use_graph=self.use_graph,
                                  max_new_tokens=max_new_tokens)
                prepare_ms = gd.last_prepare_ms
                bucket = gd.last_bucket
            else:
                gen = dec.generate(max_new_tokens=max_new_tokens)
                bucket = None
        except BaseException:
            self.by_session.pop(slot.session_id, None)
            slot.clear()                       # the cache content is unknown now
            raise
        slot.cached_ids = prompt.input_ids[0, :P - 1].clone()
        slot.cached_keys = list(prompt.image_keys)
        slot.last_used = time.time()
        slot.n_turns += 1
        wall_ms = (time.perf_counter() - t_wall) * 1e3
        n_out = gen.n_tokens
        model_ms = prefill_ms + prepare_ms + gen.decode_ms
        info = {
            "session_slot": slot.index, "session_status": status, "session_turn": slot.n_turns,
            "prefix_hit_tokens": start, "prefill_new_tokens": P - 1 - start,
            "n_prefilled_images": len(spans) - first_new_img,
            "t_prefill_ms": prefill_ms, "t_sparse_prepare_ms": prepare_ms,
            "t_decode_ms": gen.decode_ms, "t_model_turn_ms": model_ms,
            "t_model_turn_ms_wall": wall_ms,
            "decode_ms_per_token": gen.decode_ms / max(n_out, 1),
            "n_input_tokens": P, "n_output_tokens": n_out, "n_images": len(spans),
            "decode_path": self.decode, "sparse": self.sparse,
            "budget": self.budget if self.sparse else None, "bucket": bucket,
        }
        if dev.type == "cuda":
            info["peak_memory_bytes"] = torch.cuda.max_memory_allocated(dev)
        if self.offload:
            info.update(kv_offload=True, offload_cand=self.offload_kw["cand"],
                        offload_ws_rows=self.offload_kw["ws_rows"],
                        offload_sync_loads_total=int(slot.cache.n_sync_loads),
                        **{f"offload_{k}": v for k, v in
                           (getattr(slot.graph, "last_stats", None) or {}).items()})
        return gen.token_ids, info
