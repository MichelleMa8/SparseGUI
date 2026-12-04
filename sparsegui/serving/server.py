"""OpenAI-compatible inference server with a per-session prefix cache.

Each session keeps its KV cache between requests, so a step only prefills the new
screenshot and reply. Decoding is greedy, dense or Indexer-sparse. Pass a session id via
``extra_body={"session_id": ...}`` or an ``X-Session-Id`` header.

    python -m sparsegui.serving.server --config configs/serve.yaml
"""
from __future__ import annotations

import argparse
import binascii
import json
import re
import threading
import time
import uuid
from pathlib import Path

import torch
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from sparsegui.hub import DEFAULT_INDEXER

STATE: dict = {}
SESSION_HEADER = "x-session-id"
DEFAULT_MAX_TOKENS = 512


class FifoLock:
    """A mutex granted in arrival order: sessions sharing a replica are served first
    come, first served. One generation at a time per replica."""

    def __init__(self):
        self._cv = threading.Condition()
        self._next = 0
        self._serving = 0

    def __enter__(self):
        with self._cv:
            ticket = self._next
            self._next += 1
            while ticket != self._serving:
                self._cv.wait()
        return self

    def __exit__(self, *exc):
        with self._cv:
            self._serving += 1
            self._cv.notify_all()


_GEN_LOCK = FifoLock()


class ChatRequest(BaseModel):
    model: str | None = None
    messages: list
    max_tokens: int | None = None
    max_completion_tokens: int | None = None
    temperature: float | None = 0.0
    top_p: float | None = None
    top_k: int | None = None
    stream: bool = False
    n: int | None = None
    stop: str | list | None = None
    tools: list | None = None
    session_id: str | None = None


def _error(status: int, message: str, code: str, etype: str = "invalid_request_error"):
    # OpenAI error shape; the SDK surfaces ``message`` in the exception text.
    return JSONResponse(status_code=status,
                        content={"error": {"message": message, "type": etype, "code": code}})


def _log_request(session_id, n_prompt: int, info: dict | None = None,
                 error: str | None = None) -> None:
    """Append one request's record to ``--log-dir/<session_id>.jsonl`` (never fails)."""
    d = STATE.get("log_dir")
    if d is None:
        return
    try:
        rec = {"ts": time.time(), "session_id": session_id, "ctx": n_prompt,
               "ok": error is None, "error": error, **(info or {})}
        name = re.sub(r"[^A-Za-z0-9_.-]", "_", str(session_id or "_nosession"))[:128]
        with open(Path(d) / f"{name}.jsonl", "a") as f:
            f.write(json.dumps(rec, default=str) + "\n")
    except Exception as e:                                       # noqa: BLE001
        print(f"[serve] request log failed: {type(e).__name__}: {e}", flush=True)


def build_app() -> FastAPI:
    app = FastAPI(title="SparseGUI inference server")

    @app.middleware("http")
    async def _stamp_arrival(request: Request, call_next):
        request.state.t_arrival = time.perf_counter()
        return await call_next(request)

    @app.get("/v1/models")
    def list_models():
        return {"object": "list", "data": [{"id": STATE["served_name"], "object": "model",
                                            "owned_by": "sparsegui"}]}

    @app.get("/health")
    def health():
        engine = STATE["engine"]
        return {"status": "ok", "model": STATE["served_name"], "attn": STATE["attn"],
                "session_slots": len(engine.slots), "kv_offload": engine.offload,
                "evict_active": engine.evict_active}

    @app.post("/v1/chat/completions")
    @torch.no_grad()
    def chat_completions(req: ChatRequest, request: Request = None):
        from sparsegui.agent.chat_inputs import ImageStats
        from sparsegui.engine.prefix_cache import ContextTooLong, SlotsBusy, build_prompt_inputs

        processor, engine = STATE["processor"], STATE["engine"]
        t_recv = time.perf_counter()
        t_arrival = getattr(getattr(request, "state", None), "t_arrival", t_recv)
        headers = request.headers if request is not None else {}
        session_id = req.session_id or headers.get(SESSION_HEADER)
        max_new_tokens = next((v for v in (req.max_tokens, req.max_completion_tokens)
                               if v is not None), DEFAULT_MAX_TOKENS)
        if req.stream:
            return _error(400, "streaming is not supported", "unsupported_stream")
        if (req.n or 1) != 1:
            return _error(400, "only n=1 is supported", "unsupported_n")
        if req.stop:
            return _error(400, "stop sequences are not supported", "unsupported_stop")
        if req.tools:
            return _error(400, "tools are not supported (the agent's tools live in its "
                               "system prompt)", "unsupported_tools")
        if max_new_tokens < 1:
            return _error(400, f"max_tokens must be >= 1, got {max_new_tokens}", "bad_max_tokens")
        if (req.temperature or 0.0) > 0 and not STATE["force_greedy"]:
            return _error(400, "the server decodes greedily; send temperature 0 or start it "
                               "with --force-greedy", "unsupported_sampling")
        if max_new_tokens > engine.max_new_tokens:
            return _error(400, f"max_tokens {max_new_tokens} > the server's --max-new-tokens "
                               f"{engine.max_new_tokens}", "max_tokens_too_large")
        img_stats = ImageStats()
        try:
            prompt = build_prompt_inputs(processor, req.messages, STATE["image_cache"], img_stats)
        except (KeyError, TypeError, ValueError, binascii.Error, OSError) as e:
            return _error(400, f"could not build the prompt: {type(e).__name__}: {e}", "bad_request")
        t_preprocessed = time.perf_counter()
        n_prompt = prompt.prompt_len
        # the decode bucket is sized for the engine's --max-new-tokens, whatever the
        # request's max_tokens (the same check as `SessionEngine.check_fits`)
        if n_prompt - 1 + engine.max_new_tokens > engine.capacity:
            return _error(413, f"context_length_exceeded: prompt has {n_prompt} tokens + "
                               f"--max-new-tokens {engine.max_new_tokens} > {engine.capacity}",
                          "context_length_exceeded")
        with _GEN_LOCK:
            t_admitted = time.perf_counter()
            try:
                gen_ids, info = engine.run(prompt, session_id, max_new_tokens)
            except ContextTooLong as e:
                _log_request(session_id, n_prompt, error="context_length_exceeded")
                return _error(413, f"context_length_exceeded: {e}", "context_length_exceeded")
            except SlotsBusy as e:
                _log_request(session_id, n_prompt, error="slots_busy")
                return _error(503, f"slots_busy: {e}", "slots_busy", etype="server_error")
            except torch.cuda.OutOfMemoryError as e:
                _log_request(session_id, n_prompt, error="out_of_memory")
                torch.cuda.empty_cache()
                return _error(500, f"CUDA out of memory at {n_prompt} prompt tokens: {e}",
                              "out_of_memory", etype="server_error")
        text = processor.decode(gen_ids, skip_special_tokens=True)
        t_done = time.perf_counter()
        last = gen_ids[-1] if gen_ids else None
        finish_reason = ("length" if len(gen_ids) >= max_new_tokens and last not in engine.eos
                         else "stop")
        timing = dict(info, http_parse_ms=(t_recv - t_arrival) * 1e3,
                      preprocess_ms=(t_preprocessed - t_recv) * 1e3,
                      image_preproc_ms=prompt.image_preproc_ms,
                      n_new_request_images=prompt.n_new_images,
                      queue_wait_ms=(t_admitted - t_preprocessed) * 1e3,
                      t_server_total_ms=(t_done - t_arrival) * 1e3)
        _log_request(session_id, n_prompt, info=timing)
        n_visual = int((prompt.mm_token_type_ids == 1).sum())
        return {
            "id": f"chatcmpl-{uuid.uuid4().hex[:24]}", "object": "chat.completion",
            "created": int(time.time()), "model": req.model or STATE["served_name"],
            "session_id": session_id,
            "choices": [{"index": 0, "finish_reason": finish_reason,
                         "message": {"role": "assistant", "content": text}}],
            "usage": {"prompt_tokens": n_prompt, "completion_tokens": len(gen_ids),
                      "total_tokens": n_prompt + len(gen_ids), "visual_tokens": n_visual},
            "timing": timing,
        }

    @app.get("/v1/sessions")
    def list_sessions():
        engine, ic = STATE["engine"], STATE["image_cache"]
        return {"slots": engine.sessions(), "evictions": engine.n_evictions,
                "image_cache": {"hits": ic.hits, "misses": ic.misses}}

    @app.post("/v1/sessions/{session_id}/release")
    def release_session(session_id: str):
        with _GEN_LOCK:
            return {"released": STATE["engine"].release(session_id)}

    return app


def build_engine(model, a):
    """`engine.prefix_cache.SessionEngine` from the command-line options."""
    from sparsegui.engine.prefix_cache import SessionEngine
    from sparsegui.indexer import load_indexer, resolve_resident
    from sparsegui.utils import eos_ids

    indexer = resident = None
    if a.attn == "sparse":
        indexer = load_indexer(a.indexer, device=model.device)
        resident = resolve_resident(a.resident, indexer)
    buckets = tuple(int(b) for b in str(a.buckets).split(",")) if a.buckets else None
    kw = {}
    if a.kv_offload:
        kw = dict(offload=True, offload_cand=a.offload_cand, offload_ws_rows=a.offload_ws_rows,
                  offload_host_capacity=a.offload_host_capacity)
    return SessionEngine(model, sorted(eos_ids(model)), n_slots=a.session_slots,
                         capacity=a.session_capacity, max_new_tokens=a.max_new_tokens,
                         decode=a.decode, backend=a.decode_backend, indexer=indexer,
                         resident=resident, budget=a.budget, buckets=buckets,
                         ttl_s=a.session_ttl,
                         evict_active=not a.no_evict_active, prefill_chunk=a.prefill_chunk, **kw)


def parse_args(argv=None):
    from sparsegui.engine.factory import add_offload_args

    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", default=None)
    known, _ = pre.parse_known_args(argv)
    ap = argparse.ArgumentParser(description="SparseGUI OpenAI-compatible server",
                                 parents=[pre])
    ap.add_argument("--model", default="meituan/EvoCUA-8B-20260105",
                    help="checkpoint directory or Hugging Face model id")
    ap.add_argument("--served-name", default=None, help="name reported by /v1/models")
    ap.add_argument("--prefill-attn", default="flash_attention_2",
                    choices=["flash_attention_2", "sdpa", "eager"],
                    help="transformers attention implementation used for the prefill")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--device", default="cuda:0", help="the GPU holding model and KV slots")
    ap.add_argument("--force-greedy", action="store_true",
                    help="ignore request sampling parameters instead of rejecting them")
    g = ap.add_argument_group("decoding")
    g.add_argument("--attn", choices=("dense", "sparse"), default="sparse")
    g.add_argument("--indexer", default=DEFAULT_INDEXER,
                   help="--attn sparse: Hub id, released folder or .pt checkpoint")
    g.add_argument("--resident", default=None,
                   help="resident-set JSON (default: the one stored with the checkpoint)")
    g.add_argument("--budget", type=int, default=2048)
    g.add_argument("--decode", choices=("graph", "hf"), default="graph",
                   help="graph: CUDA-graph decoder; hf: transformers decode (dense reference)")
    g.add_argument("--decode-backend", default="flash", help="decode attention kernel")
    g.add_argument("--buckets", default=None, help="comma-separated capacity buckets")
    g.add_argument("--max-new-tokens", type=int, default=2048,
                   help="largest max_tokens a request may ask for")
    g = ap.add_argument_group("prefix cache")
    g.add_argument("--session-slots", type=int, default=1,
                   help="preallocated KV slots = sessions resident at once")
    g.add_argument("--session-capacity", type=int, default=160_000,
                   help="tokens per slot (prompt + --max-new-tokens)")
    g.add_argument("--session-ttl", type=float, default=3600.0,
                   help="seconds after which an idle session's slot may be reused")
    g.add_argument("--no-evict-active", action="store_true",
                   help="refuse (503) a new session when every slot holds a live one")
    g.add_argument("--prefill-chunk", type=int, default=8192,
                   help="prefill a longer new segment in pieces of about this many tokens")
    g.add_argument("--log-dir", default=None,
                   help="append each request's record to DIR/<session_id>.jsonl")
    add_offload_args(ap)
    if known.config:
        from sparsegui.utils import yaml_defaults
        yaml_defaults(ap, known.config)
    a = ap.parse_args(argv)
    if a.kv_offload and not (a.attn == "sparse" and a.decode == "graph"):
        ap.error("--kv-offload needs --attn sparse --decode graph")
    if a.attn == "sparse" and a.decode != "graph":
        ap.error("--attn sparse needs --decode graph")
    return a


def main(argv=None) -> None:
    import uvicorn

    from sparsegui.agent.model import load_model
    from sparsegui.engine.prefix_cache import ImageFeatureCache

    a = parse_args(argv)
    model, processor = load_model(a.model, attn_implementation=a.prefill_attn,
                                  device_map={"": a.device})
    engine = build_engine(model, a)
    if a.log_dir:
        Path(a.log_dir).mkdir(parents=True, exist_ok=True)
    served = a.served_name or Path(str(a.model)).name
    STATE.update(model=model, processor=processor, engine=engine,
                 image_cache=ImageFeatureCache(processor), served_name=served,
                 attn=a.attn, force_greedy=a.force_greedy, log_dir=a.log_dir)
    print(f"[serve] {served} on {a.host}:{a.port}: {a.session_slots} slot(s) x "
          f"{a.session_capacity} tokens, attn={a.attn}"
          + (f"@{a.budget}" if a.attn == "sparse" else "")
          + (f", KV offload ({engine.host_bytes() / 2**30:.1f} GiB pinned host memory)"
             if a.kv_offload else ""), flush=True)
    try:
        uvicorn.run(build_app(), host=a.host, port=a.port, log_level="warning")
    finally:
        engine.close()


if __name__ == "__main__":
    main()
