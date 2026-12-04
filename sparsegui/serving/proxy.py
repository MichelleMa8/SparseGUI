"""Optional: several server replicas behind one session-aware endpoint.

Starts one server per GPU and routes each session to the
replica holding its KV cache. Unknown options are passed to every replica.

    python -m sparsegui.serving.proxy --gpus 4 --port 8000 \\
        --model meituan/EvoCUA-8B-20260105 --attn sparse
"""
from __future__ import annotations

import argparse
import asyncio
import collections
import json
import os
import signal
import subprocess
import sys
import threading
import time
import uuid
from urllib.parse import quote
from dataclasses import dataclass, field

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

STATE: dict = {}


# --------------------------------------------------------------------------- #
# routing state (pure; driven by the proxy's event loop)
# --------------------------------------------------------------------------- #
class SessionRouter:
    """Session pinning, admission and expiry over a set of replicas.

    ``slots``: url -> session slots of that replica, or None (no admission limit).
    """

    def __init__(self, urls: list[str], slots: dict[str, int | None], ttl_s: float):
        self.urls = list(urls)
        self.slots = dict(slots)
        self.ttl_s = float(ttl_s)
        self.up = {u: True for u in self.urls}
        self.pinned: dict[str, str] = {}
        self.last_seen: dict[str, float] = {}
        self.inflight: dict[str, int] = {}

    def active(self, url: str) -> int:
        return sum(1 for u in self.pinned.values() if u == url)

    def has_room(self, url: str) -> bool:
        n = self.slots.get(url)
        return self.up[url] and (n is None or self.active(url) < n)

    def route(self, session_id: str, now: float) -> str | None:
        """The replica of a session; None if it is new and no slot is free (wait and
        retry)."""
        url = self.pinned.get(session_id)
        if url is None:
            free = [u for u in self.urls if self.has_room(u)]
            if not free:
                return None
            url = min(free, key=self.active)
            self.pinned[session_id] = url
        self.last_seen[session_id] = now
        return url

    def begin(self, session_id: str) -> None:
        self.inflight[session_id] = self.inflight.get(session_id, 0) + 1

    def end(self, session_id: str, now: float) -> None:
        n = self.inflight.get(session_id, 0) - 1
        if n > 0:
            self.inflight[session_id] = n
        else:
            self.inflight.pop(session_id, None)
        if session_id in self.pinned:
            self.last_seen[session_id] = now

    def release(self, session_id: str) -> str | None:
        """Unpin; the replica that held the session (None if it was not pinned)."""
        self.last_seen.pop(session_id, None)
        return self.pinned.pop(session_id, None)

    def expire(self, now: float) -> list[tuple[str, str]]:
        """Unpin sessions idle (no request in flight) for longer than the TTL."""
        out = [(s, u) for s, u in self.pinned.items()
               if not self.inflight.get(s) and now - self.last_seen.get(s, now) > self.ttl_s]
        for s, _ in out:
            self.release(s)
        return out

    def set_up(self, url: str, up: bool) -> list[str]:
        """Mark a replica up / down; going down unpins (and returns) its sessions."""
        self.up[url] = up
        if up:
            return []
        gone = [s for s, u in self.pinned.items() if u == url]
        for s in gone:
            self.release(s)
        return gone


def _body_session_id(body: bytes) -> str | None:
    try:
        sid = json.loads(body).get("session_id")
    except (ValueError, AttributeError):
        return None
    return sid if isinstance(sid, str) else None


# --------------------------------------------------------------------------- #
# replicas
# --------------------------------------------------------------------------- #
@dataclass
class Replica:
    index: int
    url: str
    cmd: list[str]
    env: dict
    procs: list[subprocess.Popen] = field(default_factory=list)
    restarts: int = 0

    def start(self) -> None:
        self.procs = [subprocess.Popen(self.cmd, env=self.env)]

    def exited(self) -> bool:
        return any(p.poll() is not None for p in self.procs)

    def stop(self, timeout: float = 20.0) -> None:
        for p in self.procs:
            if p.poll() is None:
                p.terminate()
        for p in self.procs:
            try:
                p.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                p.kill()


def replica_command(gpu: str, port: int, base_cmd: list[str],
                    env: dict) -> tuple[list[str], dict]:
    """Command line and environment of the replica on GPU ``gpu``."""
    return (list(base_cmd) + ["--port", str(port), "--device", "cuda:0"],
            dict(env, CUDA_VISIBLE_DEVICES=gpu))


def _wait_ready(urls: list[str], procs_ok, timeout: float) -> set[int]:
    """Indices of ``urls`` whose /health answers 200 within ``timeout`` (blocking)."""
    deadline = time.time() + timeout
    ready: set[int] = set()
    with httpx.Client(timeout=5) as c:
        while time.time() < deadline and len(ready) < len(urls):
            for i, u in enumerate(urls):
                if i in ready:
                    continue
                if not procs_ok(i):
                    return ready
                try:
                    if c.get(f"{u}/health").status_code == 200:
                        ready.add(i)
                except Exception:                                # noqa: BLE001
                    pass
            if len(ready) < len(urls):
                time.sleep(3)
    return ready


def _supervise(loop: asyncio.AbstractEventLoop, interval: float = 5.0) -> None:
    """Restart replicas whose processes exited (a thread: restarts block on loading)."""
    while not STATE.get("stopping"):
        time.sleep(interval)
        for rep in STATE["replicas"]:
            if STATE.get("stopping") or not rep.procs or not rep.exited():
                continue
            rep.stop()
            gone = asyncio.run_coroutine_threadsafe(_mark(rep.url, False), loop).result()
            print(f"[proxy] replica {rep.index} exited; {len(gone)} session(s) lost",
                  file=sys.stderr, flush=True)
            if rep.restarts >= STATE["max_restarts"]:
                print(f"[proxy] replica {rep.index}: restart budget spent, left down",
                      file=sys.stderr, flush=True)
                rep.procs = []
                continue
            rep.restarts += 1
            rep.start()
            if _wait_ready([rep.url], lambda _: not rep.exited(), STATE["ready_timeout"]):
                asyncio.run_coroutine_threadsafe(_mark(rep.url, True), loop).result()
                print(f"[proxy] replica {rep.index} restarted", flush=True)
            elif not rep.exited():
                rep.stop()


async def _mark(url: str, up: bool) -> list[str]:
    gone = STATE["router"].set_up(url, up)
    async with STATE["cond"]:
        STATE["cond"].notify_all()
    return gone


def _release_url(url: str, session_id: str) -> str:
    return f"{url}/v1/sessions/{quote(session_id, safe='')}/release"


async def _release(key: str, url: str) -> None:
    """Unpin ``key`` (unless another request of it is still in flight), wake the
    admission queue and free the session's slot on its replica."""
    r: SessionRouter = STATE["router"]
    if r.inflight.get(key) or r.pinned.get(key) != url:
        return
    r.release(key)
    async with STATE["cond"]:
        STATE["cond"].notify_all()
    try:
        await STATE["client"].post(_release_url(url, key))
    except Exception:                                            # noqa: BLE001
        pass


async def _expire_loop(interval: float = 30.0) -> None:
    r: SessionRouter = STATE["router"]
    while True:
        await asyncio.sleep(interval)
        expired = r.expire(time.time())
        for sid, url in expired:
            try:
                await STATE["client"].post(_release_url(url, sid))
            except Exception:                                    # noqa: BLE001
                pass
        if expired:
            async with STATE["cond"]:
                STATE["cond"].notify_all()


# --------------------------------------------------------------------------- #
# proxy
# --------------------------------------------------------------------------- #
async def _admit(key: str) -> str | None:
    """Route ``key``; a new session that finds no free slot -- or others already waiting
    -- queues, first come first served, until a slot is free or the admission timeout."""
    r: SessionRouter = STATE["router"]
    q = STATE["queue"]
    if key in r.pinned or not q:
        url = r.route(key, time.time())
        if url is not None:
            return url
    me = object()
    q.append(me)
    deadline = time.time() + STATE["admission_timeout"]
    cond = STATE["cond"]
    async with cond:
        while True:
            if q[0] is me:
                url = r.route(key, time.time())
                if url is not None:
                    q.popleft()
                    cond.notify_all()
                    return url
            left = deadline - time.time()
            if left <= 0:
                q.remove(me)
                cond.notify_all()
                return None
            try:
                await asyncio.wait_for(cond.wait(), timeout=min(left, 10.0))
            except asyncio.TimeoutError:
                pass


def build_app() -> FastAPI:
    app = FastAPI(title="SparseGUI proxy")

    @app.on_event("startup")
    async def _startup():
        STATE["cond"] = asyncio.Condition()
        loop = asyncio.get_running_loop()
        threading.Thread(target=_supervise, args=(loop,), daemon=True).start()
        STATE["expire_task"] = asyncio.create_task(_expire_loop())

    @app.get("/health")
    async def health():
        r = STATE["router"]
        return {"status": "ok", "replicas": [u for u in r.urls if r.up[u]]}

    @app.get("/v1/models")
    async def models():
        return {"object": "list",
                "data": [{"id": STATE["served_name"], "object": "model", "owned_by": "sparsegui"}]}

    @app.post("/v1/chat/completions")
    async def chat(req: Request):
        body = await req.body()
        headers = {"content-type": "application/json"}
        sid = req.headers.get("x-session-id")
        if sid is not None:
            headers["x-session-id"] = sid
        key = _body_session_id(body) or sid
        anonymous = key is None
        if anonymous:
            # A slot like any session's (admitted, never evicting a live session), freed
            # right after the reply.
            key = f"anon-{uuid.uuid4().hex}"
            headers["x-session-id"] = key
        r: SessionRouter = STATE["router"]
        new = key not in r.pinned
        url = await _admit(key)
        if url is None:
            return JSONResponse(status_code=503, content={"error": {
                "message": "no replica with a free session slot", "type": "server_error",
                "code": "cluster_busy"}})
        r.begin(key)
        ok = False
        try:
            resp = await STATE["client"].post(f"{url}/v1/chat/completions", content=body,
                                              headers=headers)
            ok = resp.status_code < 400
            try:
                content = resp.json()
            except ValueError:
                content = {"error": {"message": resp.text[:2000], "type": "server_error",
                                     "code": "bad_replica_response"}}
            if anonymous and isinstance(content, dict) and "session_id" in content:
                content["session_id"] = None
            return JSONResponse(status_code=resp.status_code, content=content)
        except Exception as e:                                   # noqa: BLE001
            return JSONResponse(status_code=502, content={"error": {
                "message": f"replica {url}: {type(e).__name__}: {e}", "type": "server_error",
                "code": "replica_unreachable"}})
        finally:
            r.end(key, time.time())
            if anonymous or (new and not ok):
                await _release(key, url)

    @app.post("/v1/sessions/{session_id}/release")
    async def release(session_id: str):
        url = STATE["router"].release(session_id)
        if url is None:
            return {"released": False}
        async with STATE["cond"]:
            STATE["cond"].notify_all()
        try:
            return (await STATE["client"].post(_release_url(url, session_id))).json()
        except Exception as e:                                   # noqa: BLE001
            return {"released": True, "replica_error": f"{type(e).__name__}: {e}"}

    @app.get("/v1/sessions")
    async def sessions():
        r = STATE["router"]
        out = {}
        for u in r.urls:
            try:
                out[u] = (await STATE["client"].get(f"{u}/v1/sessions")).json()
            except Exception as e:                               # noqa: BLE001
                out[u] = {"error": f"{type(e).__name__}: {e}"}
        return {"pinned": len(r.pinned), "replicas": out}

    return app


def main() -> None:
    import uvicorn

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--gpus", type=int, default=1, help="number of GPUs (one replica each)")
    ap.add_argument("--port", type=int, default=8000, help="proxy port")
    ap.add_argument("--replica-base-port", type=int, default=8001)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--model", default="meituan/EvoCUA-8B-20260105")
    ap.add_argument("--served-name", default=None)
    ap.add_argument("--ready-timeout", type=int, default=1800)
    ap.add_argument("--session-ttl", type=float, default=1200.0,
                    help="release a session idle for this many seconds (also passed to "
                         "the replicas)")
    ap.add_argument("--admission-timeout", type=float, default=3600.0,
                    help="a new session waits this long for a free slot (then 503)")
    ap.add_argument("--max-restarts", type=int, default=3)
    a, passthrough = ap.parse_known_args()
    served = a.served_name or os.path.basename(str(a.model).rstrip("/"))
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    gpu_ids = ([g.strip() for g in visible.split(",") if g.strip()] if visible
               else [str(i) for i in range(a.gpus)])
    if len(gpu_ids) < a.gpus:
        sys.exit(f"[proxy] --gpus {a.gpus} but only {len(gpu_ids)} visible GPU(s)")

    base = [sys.executable, "-m", "sparsegui.serving.server", "--host", a.host,
            "--model", a.model, "--served-name", served,
            "--session-ttl", str(a.session_ttl)] + passthrough
    replicas: list[Replica] = []
    for i in range(a.gpus):
        port = a.replica_base_port + i
        cmd, env = replica_command(gpu_ids[i], port, base, dict(os.environ))
        rep = Replica(i, f"http://{a.host}:{port}", cmd, env)
        rep.start()
        replicas.append(rep)
        print(f"[proxy] replica {i} -> GPU {gpu_ids[i]}, port {port}", flush=True)
    STATE["stopping"] = False

    def shutdown(*_):
        STATE["stopping"] = True
        for rep in replicas:
            rep.stop()
        sys.exit(0)

    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)
    urls = [rep.url for rep in replicas]
    ready = _wait_ready(urls, lambda i: not replicas[i].exited(), a.ready_timeout)
    if len(ready) < len(replicas):
        print(f"[proxy] replicas {[i for i in range(len(replicas)) if i not in ready]} not ready "
              f"within {a.ready_timeout}s", file=sys.stderr)
        shutdown()
    with httpx.Client(timeout=10) as c:
        slots = {u: c.get(f"{u}/health").json().get("session_slots") for u in urls}
    STATE.update(replicas=replicas, router=SessionRouter(urls, slots, a.session_ttl),
                 served_name=served, max_restarts=a.max_restarts,
                 ready_timeout=a.ready_timeout, admission_timeout=a.admission_timeout,
                 queue=collections.deque(), client=httpx.AsyncClient(timeout=httpx.Timeout(1800.0)))
    print(f"[proxy] {len(replicas)} replicas ready, listening on {a.host}:{a.port}", flush=True)
    try:
        uvicorn.run(build_app(), host=a.host, port=a.port, log_level="warning")
    finally:
        shutdown()


if __name__ == "__main__":
    main()
