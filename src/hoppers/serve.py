"""Run a Hoppers ``App`` as an HTTP service (``pip install "hoppers[serve]"``).

    hoppers serve myproject.agents:app --port 8000

Endpoints
---------
``POST /v1/sessions/{id}/turns``
    Body ``{"input": "...", "role": "...", "instruction": "..."}``. ``role``
    and ``instruction`` only matter the first time a session id is seen.
    Returns the final message as JSON, or a Server-Sent Events stream when
    the request has ``Accept: text/event-stream``. An ``Idempotency-Key``
    header returns the stored answer for a repeated request.
``GET /healthz``  liveness. ``GET /readyz``  readiness (503 while draining).
``GET /metrics``  Prometheus text format.
``GET /v1/snapshot``, ``PUT /v1/snapshot``  download or load the service state
    as one file (only with ``--admin-token``; see :mod:`hoppers.snapshot`).
``/v1/admin/...``  management API: info, config, stats, agents, tools, queues,
    drain/resume, sessions, memory and swarm runs (only with ``--admin-token``;
    see :mod:`hoppers.admin`).

Sessions live in this process unless ``create_service(store=...)`` or
``--session-db PATH`` gives them a store (see :mod:`hoppers.sessions`).
Without a store, route a session id to the same replica.
"""

from __future__ import annotations

import argparse
import asyncio
import importlib
import json
import os
import time
from collections import OrderedDict
from typing import Any

from hoppers.core.app import App
from hoppers.sessions import SessionConflict, SessionStore
from hoppers.core.session import Session
from hoppers.snapshot import Snapshot, SnapshotError, restore, snapshot


class Metrics:
    """Counters for ``/metrics``. No dependency on a Prometheus client."""

    def __init__(self) -> None:
        self.turns_ok = 0
        self.turns_error = 0
        self.in_flight = 0
        self.turn_seconds = 0.0
        self.prompt_tokens = 0
        self.cached_tokens = 0
        self.llm_steps = 0
        self.tool_runs = 0
        self.queue_wait_seconds = 0.0
        self.output_tokens = 0
        self.tool_failures = 0

    def observe(self, record: Any, seconds: float) -> None:
        self.turns_ok += 1
        self.turn_seconds += seconds
        self.llm_steps += len(record.llm_steps)
        self.tool_runs += len(record.tool_runs)
        self.queue_wait_seconds += record.queue_wait
        self.prompt_tokens += record.prompt_tokens or 0
        self.cached_tokens += record.cached_tokens or 0
        self.output_tokens += record.output_tokens or 0
        self.tool_failures += sum(1 for r in record.tool_runs if r.failed)

    def render(self, sessions: int, draining: bool) -> str:
        rows = [
            ("hoppers_up", "gauge", "1 while the service runs", [("", 0 if draining else 1)]),
            ("hoppers_turns_total", "counter", "Finished turns", [
                ('{status="ok"}', self.turns_ok), ('{status="error"}', self.turns_error)]),
            ("hoppers_turns_in_flight", "gauge", "Turns running now", [("", self.in_flight)]),
            ("hoppers_turn_seconds_sum", "counter", "Total turn latency", [("", self.turn_seconds)]),
            ("hoppers_turn_seconds_count", "counter", "Turns timed", [("", self.turns_ok)]),
            ("hoppers_llm_steps_total", "counter", "Model calls", [("", self.llm_steps)]),
            ("hoppers_tool_runs_total", "counter", "Tool runs", [("", self.tool_runs)]),
            ("hoppers_prompt_tokens_total", "counter", "Prompt tokens", [("", self.prompt_tokens)]),
            ("hoppers_output_tokens_total", "counter", "Generated tokens", [("", self.output_tokens)]),
            ("hoppers_tool_failures_total", "counter", "Failed tool runs", [("", self.tool_failures)]),
            ("hoppers_cached_tokens_total", "counter", "Cached prompt tokens", [("", self.cached_tokens)]),
            ("hoppers_queue_wait_seconds_total", "counter", "Time spent waiting in queues", [("", self.queue_wait_seconds)]),
            ("hoppers_sessions", "gauge", "Sessions held in memory", [("", sessions)]),
        ]
        out: list[str] = []
        for name, kind, help_, samples in rows:
            out += [f"# HELP {name} {help_}", f"# TYPE {name} {kind}"]
            out += [f"{name}{labels} {value}" for labels, value in samples]
        return "\n".join(out) + "\n"


def _message(msg: Any) -> dict[str, Any]:
    return {"author": msg.author, "content": msg.content}


def _event(ev: Any) -> dict[str, Any]:
    data = ev.data
    if hasattr(data, "content") and hasattr(data, "author"):
        data = _message(data)
    return {"kind": ev.kind, "session_id": ev.session_id, "data": data}


def _error_response(e: Exception):
    from starlette.responses import JSONResponse

    from hoppers.guard import BudgetExceeded, CircuitOpen

    if isinstance(e, BudgetExceeded):
        return JSONResponse({"error": str(e), "kind": "budget_exceeded"}, status_code=429)
    if isinstance(e, CircuitOpen):
        return JSONResponse({"error": str(e), "kind": "circuit_open"}, status_code=503,
                            headers={"Retry-After": str(int(e.retry_after) + 1)})
    return JSONResponse({"error": str(e)}, status_code=502)


def create_service(
    app: App,
    *,
    role: str | None = None,
    instruction: str = "",
    grace: float = 30.0,
    max_sessions: int = 10_000,
    idempotency_cache: int = 1_000,
    store: SessionStore | None = None,
    extras: dict[str, Any] | None = None,
    admin_token: str | None = None,
):
    """Build the FastAPI application for ``app``.

    With a *store*, each turn loads its session from the store and saves it
    when the turn ends, so nothing is kept in this process between turns:
    restarts lose nothing and any replica can serve any session.  If two
    replicas run turns for one session at the same time, the second to
    finish gets 409.

    With an *admin_token*, ``GET /v1/snapshot`` downloads the service state
    (sessions, long-term memory and any *extras*, a ``{name: store}`` dict)
    as one file, and ``PUT /v1/snapshot`` loads one back; both need
    ``Authorization: Bearer <token>``.  Without a token those routes do not
    exist.  While one runs, new turns get 503 and running turns finish
    first.  The returned app also has ``snapshot()`` and ``restore()``
    coroutines for use from Python.
    """
    from contextlib import asynccontextmanager

    from fastapi import FastAPI
    from starlette.requests import Request
    from starlette.responses import JSONResponse, PlainTextResponse, StreamingResponse
    from starlette.routing import Route

    default_role = role or next(iter(app._agents))
    metrics = Metrics()
    sessions: OrderedDict[str, Session] = OrderedDict()
    busy: set[str] = set()
    stored: OrderedDict[str, dict[str, Any]] = OrderedDict()
    state = {"draining": False, "paused": False}

    async def get_session(sid: str, body: dict[str, Any]) -> Session:
        if store is not None:
            found = await store.load(sid)
            if found is not None:
                return found
        elif sid in sessions:
            sessions.move_to_end(sid)
            return sessions[sid]
        if store is None and len(sessions) >= max_sessions:
            for old in list(sessions):  # evict the least recently used idle session
                if old not in busy:
                    del sessions[old]
                    break
            else:
                raise OverflowError
        s = app.session(
            sid,
            role=body.get("role") or default_role,
            instruction=body.get("instruction", instruction),
        )
        if store is None:
            sessions[sid] = s
        return s

    async def turn(request: Request):
        if state["draining"]:
            return JSONResponse({"error": "shutting down"}, status_code=503, headers={"Retry-After": "5"})
        if state["paused"]:
            return JSONResponse({"error": "snapshot in progress"}, status_code=503, headers={"Retry-After": "2"})
        sid = request.path_params["sid"]
        try:
            body = await request.json()
            text = body["input"]
            if not isinstance(text, str):
                raise TypeError
        except Exception:
            return JSONResponse({"error": 'body must be JSON like {"input": "..."}'}, status_code=400)
        key = request.headers.get("idempotency-key")
        if key and (sid, key) in stored:  # type: ignore[comparison-overlap]
            return JSONResponse(stored[(sid, key)])  # type: ignore[index]
        if sid in busy:
            return JSONResponse({"error": "session already has a turn running"}, status_code=409)
        busy.add(sid)  # claimed before any await, so a snapshot waits for this turn
        try:
            session = await get_session(sid, body)
        except ValueError as e:  # unknown role
            busy.discard(sid)
            return JSONResponse({"error": str(e)}, status_code=400)
        except OverflowError:
            busy.discard(sid)
            return JSONResponse({"error": "too many active sessions"}, status_code=503)
        except BaseException:
            busy.discard(sid)
            raise

        metrics.in_flight += 1
        started = time.perf_counter()

        def done(ok: bool) -> None:
            busy.discard(sid)
            metrics.in_flight -= 1
            if not ok:
                metrics.turns_error += 1

        if "text/event-stream" in request.headers.get("accept", ""):
            async def events():
                ok = False
                try:
                    async for ev in app.stream(session, text):
                        yield f"data: {json.dumps(_event(ev), default=str)}\n\n"
                    if store is not None:
                        await store.save(session)
                    ok = True
                except Exception as e:
                    yield f"event: error\ndata: {json.dumps({'error': str(e)})}\n\n"
                finally:
                    if ok:
                        metrics.turns_ok += 1
                        metrics.turn_seconds += time.perf_counter() - started
                    done(ok)
            return StreamingResponse(events(), media_type="text/event-stream")

        try:
            result = await app.submit(session, text)
            if store is not None:
                await store.save(session)
        except SessionConflict:
            done(False)
            return JSONResponse({"error": "session was changed by another turn"}, status_code=409)
        except Exception as e:
            done(False)
            return _error_response(e)
        metrics.observe(result.record, time.perf_counter() - started)
        done(True)
        payload = {"session_id": sid, "response": _message(result.response), "reason": result.reason}
        if key:
            stored[(sid, key)] = payload  # type: ignore[index]
            while len(stored) > idempotency_cache:
                stored.popitem(last=False)
        return JSONResponse(payload)

    async def healthz(request: Request):
        return JSONResponse({"status": "ok"})

    async def readyz(request: Request):
        if state["draining"]:
            return JSONResponse({"status": "draining"}, status_code=503)
        return JSONResponse({"status": "ready", "in_flight": metrics.in_flight})

    async def metrics_view(request: Request):
        return PlainTextResponse(
            metrics.render(len(sessions), state["draining"]),
            media_type="text/plain; version=0.0.4",
        )

    class Unavailable(Exception):
        pass

    @asynccontextmanager
    async def quiesced(wait: float):
        """Refuse new turns and wait (up to *wait* seconds) for running ones."""
        if state["paused"] or state["draining"]:
            raise Unavailable("another snapshot or restore is running, or the service is shutting down")
        state["paused"] = True
        try:
            deadline = time.monotonic() + wait
            while busy:
                if time.monotonic() > deadline:
                    raise Unavailable(f"{len(busy)} turns still running after {wait:g}s")
                await asyncio.sleep(0.05)
            yield
        finally:
            state["paused"] = False

    sess_target: Any = store if store is not None else sessions

    async def take_snapshot(wait: float = 30.0) -> Snapshot:
        """Pause turns, capture sessions, memory and extras, resume."""
        async with quiesced(wait):
            return await snapshot(app, sessions=sess_target, extras=extras)

    async def load_snapshot(
        snap: Snapshot, *, replace: bool = True, wait: float = 30.0, partial: bool = False
    ) -> dict[str, int]:
        """Pause turns and load *snap*; see :func:`hoppers.restore`."""
        async with quiesced(wait):
            done = await restore(snap, app, sessions=sess_target, extras=extras, replace=replace, partial=partial)
            stored.clear()
            return done

    def authorized(request: Request) -> bool:
        import hmac

        got = request.headers.get("authorization", "")
        return admin_token is not None and hmac.compare_digest(got, f"Bearer {admin_token}")

    def _wait(request: Request) -> float:
        try:
            return max(0.0, float(request.query_params.get("wait", 30)))
        except ValueError:
            return 30.0

    async def snapshot_get(request: Request):
        from starlette.responses import Response

        if not authorized(request):
            return JSONResponse({"error": "unauthorized"}, status_code=401)
        try:
            snap = await take_snapshot(_wait(request))
        except Unavailable as e:
            return JSONResponse({"error": str(e)}, status_code=503, headers={"Retry-After": "5"})
        except SnapshotError as e:
            return JSONResponse({"error": str(e)}, status_code=500)
        name = time.strftime("hoppers-%Y%m%d-%H%M%S.hsnap", time.gmtime(snap.created))
        return Response(
            snap.dumps(),
            media_type="application/octet-stream",
            headers={"Content-Disposition": f'attachment; filename="{name}"', "X-Hoppers-Counts": json.dumps(snap.counts())},
        )

    async def snapshot_put(request: Request):
        if not authorized(request):
            return JSONResponse({"error": "unauthorized"}, status_code=401)
        mode = request.query_params.get("mode", "replace")
        if mode not in ("replace", "merge"):
            return JSONResponse({"error": "mode must be replace or merge"}, status_code=400)
        try:
            snap = Snapshot.loads(await request.body())
            done = await load_snapshot(
                snap, replace=mode == "replace", wait=_wait(request),
                partial=request.query_params.get("partial") == "1",
            )
        except Unavailable as e:
            return JSONResponse({"error": str(e)}, status_code=503, headers={"Retry-After": "5"})
        except SnapshotError as e:
            return JSONResponse({"error": str(e)}, status_code=400)
        return JSONResponse({"restored": done})

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        await app.__aenter__()
        try:
            yield
        finally:
            if swarm_runs is not None:
                await swarm_runs.close()
            state["draining"] = True  # readiness fails, new turns get 503
            deadline = time.monotonic() + grace
            while metrics.in_flight and time.monotonic() < deadline:
                await asyncio.sleep(0.1)
            await app.aclose()

    routes = [
        Route("/v1/sessions/{sid}/turns", turn, methods=["POST"]),
        Route("/healthz", healthz),
        Route("/readyz", readyz),
        Route("/metrics", metrics_view),
    ]
    if admin_token:
        routes.append(Route("/v1/snapshot", snapshot_get, methods=["GET"]))
        routes.append(Route("/v1/snapshot", snapshot_put, methods=["PUT"]))
    swarm_runs = None
    service = FastAPI(routes=routes, lifespan=lifespan, title="Hoppers", docs_url=None, redoc_url=None, openapi_url=None)
    if admin_token:
        from hoppers.admin import ServiceContext, install

        swarm_runs = install(service, ServiceContext(
            app=app, metrics=metrics, sessions=sessions, busy=busy, state=state, store=store, extras=extras,
            default_role=default_role,
            limits={"max_sessions": max_sessions, "idempotency_cache": idempotency_cache, "grace": grace},
        ), admin_token)
    service.snapshot = take_snapshot  # type: ignore[attr-defined]
    service.restore = load_snapshot  # type: ignore[attr-defined]
    return service


def load_app(spec: str) -> App:
    """Import ``"module:attr"``. ``attr`` is an App, or a function returning one."""
    module, _, attr = spec.partition(":")
    obj = getattr(importlib.import_module(module), attr)
    if callable(obj) and not isinstance(obj, App):
        try:
            obj = obj()
        except TypeError as e:
            raise SystemExit(f"{spec} is neither an App nor a function that returns one: {e}")
    if not isinstance(obj, App):
        raise SystemExit(f"{spec} is not a hoppers App")
    return obj


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="hoppers serve")
    p.add_argument("app", help="module:attr of your Hoppers App")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--role", default=None, help="role for new sessions (default: first agent)")
    p.add_argument("--instruction", default="")
    p.add_argument("--json-logs", action="store_true", help="log one JSON object per line")
    p.add_argument("--log-level", default="INFO")
    p.add_argument("--session-db", default=None, metavar="PATH",
                   help="keep sessions in this SQLite file so they survive restarts")
    p.add_argument("--session-ttl", type=float, default=None, help="seconds to keep an idle stored session")
    p.add_argument("--admin-token", default=os.environ.get("HOPPERS_ADMIN_TOKEN"), metavar="TOKEN",
                   help="enable GET/PUT /v1/snapshot with this bearer token (or set HOPPERS_ADMIN_TOKEN)")
    p.add_argument("--grace", type=float, default=30.0, help="seconds to let running turns finish on shutdown")
    a = p.parse_args(argv)
    try:
        import uvicorn
    except ImportError:
        raise SystemExit('hoppers serve needs the serve extra: pip install "hoppers[serve]"')
    import logging

    handler = logging.StreamHandler()
    if a.json_logs:
        from hoppers.observe import JsonFormatter

        handler.setFormatter(JsonFormatter())
    logging.getLogger("hoppers").addHandler(handler)
    logging.getLogger("hoppers").setLevel(a.log_level.upper())
    loaded = load_app(a.app)
    from hoppers.observe import LoggingObserver

    if not any(isinstance(o, LoggingObserver) for o in loaded.observers):
        loaded.observers.append(LoggingObserver())
    store = None
    if a.session_db:
        from hoppers.sessions import SQLiteSessionStore

        store = SQLiteSessionStore(a.session_db, ttl=a.session_ttl)
    service = create_service(loaded, role=a.role, instruction=a.instruction, grace=a.grace, store=store, admin_token=a.admin_token)
    uvicorn.run(service, host=a.host, port=a.port, timeout_graceful_shutdown=int(a.grace) + 5)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
