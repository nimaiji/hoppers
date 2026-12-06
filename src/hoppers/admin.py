"""Management API for a running Hoppers service (``pip install "hoppers[serve]"``).

Everything here lives under ``/v1/admin`` and needs ``Authorization: Bearer <admin token>``.
Without an admin token (``hoppers serve --admin-token`` / ``HOPPERS_ADMIN_TOKEN``) none of it exists.
The OpenAPI schema is at ``GET /v1/admin/openapi.json`` (also behind the token).

======================================  =========================================================
``GET    /v1/admin/info``               version, roles, counts, whether the service is draining
``GET    /v1/admin/config``             limits and store types (no secrets)
``GET    /v1/admin/stats``              the ``/metrics`` counters as JSON
``GET    /v1/admin/agents``             roles, instructions, model names
``GET    /v1/admin/tools``              tool names, descriptions, JSON schemas
``GET    /v1/admin/queues``             queue depths and waiting sessions
``POST   /v1/admin/drain``, ``/resume``  take the replica out of rotation (``/readyz`` fails) and back
``GET    /v1/admin/sessions``           ids, roles, turn counts (``?limit=&offset=``)
``GET    /v1/admin/sessions/{id}``      one session with its history
``DELETE /v1/admin/sessions/{id}``      drop a session
``GET    /v1/admin/memory/{id}``        search long-term memory (``?query=&k=``)
``POST   /v1/admin/memory/{id}``        add a text to long-term memory
``POST   /v1/admin/swarms``             start a swarm toward a goal on this service's roles
``GET    /v1/admin/swarms``             list swarm runs
``GET    /v1/admin/swarms/{id}``        status, tasks, and the outcome when finished
``GET    /v1/admin/swarms/{id}/events`` Server-Sent Events of the run's progress
``POST   /v1/admin/swarms/{id}/cancel`` stop a run
======================================  =========================================================

Snapshot and restore stay at ``GET/PUT /v1/snapshot`` (same token).
"""

import asyncio
import hmac
import json
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any

from hoppers.core.app import App
from hoppers.core.session import Session


@dataclass
class ServiceContext:
    """What the admin routes may see and change.  Built by :func:`hoppers.serve.create_service`."""

    app: App
    metrics: Any
    sessions: dict[str, Session]
    busy: set[str]
    state: dict[str, bool]
    store: Any = None
    extras: dict[str, Any] | None = None
    default_role: str = ""
    limits: dict[str, Any] = field(default_factory=dict)


@dataclass
class SwarmRun:
    swarm: Any
    goal: str
    created: float = field(default_factory=time.time)
    finished: float | None = None
    status: str = "running"  # running, then done/partial/stopped/over_budget, or "error"
    outcome: dict[str, Any] | None = None
    error: str = ""
    events: deque = field(default_factory=lambda: deque(maxlen=1000))
    seq: int = 0  # events ever seen, so a reader can tell what it missed
    task: asyncio.Task | None = None


class SwarmRuns:
    """Swarm runs started through the API.  Finished runs are kept (newest *keep*) for reading."""

    def __init__(self, ctx: ServiceContext, keep: int = 50, max_running: int = 4) -> None:
        self.ctx, self.keep, self.max_running = ctx, keep, max_running
        self.runs: dict[str, SwarmRun] = {}

    def running(self) -> int:
        return sum(1 for r in self.runs.values() if r.status == "running")

    def start(self, goal: str, *, roles: list[str] | None, budget: dict[str, Any] | None, **options: Any) -> SwarmRun:
        from hoppers.guard import Budget
        from hoppers.swarm import Swarm

        app = self.ctx.app
        if self.running() >= self.max_running:
            raise RuntimeError(f"{self.running()} swarms already running (limit {self.max_running})")
        names = roles or list(app._agents)
        unknown = [r for r in names if r not in app._agents]
        if unknown:
            raise ValueError(f"unknown roles: {', '.join(unknown)}")
        swarm = Swarm(
            goal,
            workers={r: app._agents[r] for r in names},
            budget=Budget(**budget) if budget else None,
            tools=[t for t in app._tool_list if t.name != "change_role"],
            **{k: v for k, v in options.items() if v is not None},
        )
        run = SwarmRun(swarm, goal)
        self.runs[swarm.id] = run
        run.task = asyncio.create_task(self._drive(run))
        self._trim()
        return run

    async def _drive(self, run: SwarmRun) -> None:
        async def pump() -> None:
            async for ev in run.swarm.events():
                run.seq += 1
                run.events.append({"n": run.seq, "kind": ev.kind, "at": ev.at, "data": ev.data})

        reader = asyncio.create_task(pump())
        try:
            out = await run.swarm.run()
            run.outcome, run.status = out.to_dict(), out.status
        except asyncio.CancelledError:
            run.swarm.cancel()
            run.status, run.error = "stopped", "service shutting down"
        except Exception as e:  # a run that fails must not take the service down
            run.status, run.error = "error", f"{type(e).__name__}: {e}"
        finally:
            run.finished = time.time()
            try:
                await asyncio.wait_for(reader, 2)
            except (asyncio.TimeoutError, asyncio.CancelledError):
                reader.cancel()

    def _trim(self) -> None:
        done = [i for i, r in self.runs.items() if r.status != "running"]
        for i in done[: max(0, len(done) - self.keep)]:
            del self.runs[i]

    async def close(self) -> None:
        for r in self.runs.values():
            if r.task and not r.task.done():
                r.swarm.cancel()
        tasks = [r.task for r in self.runs.values() if r.task]
        if tasks:
            _, pending = await asyncio.wait(tasks, timeout=5)
            for t in pending:
                t.cancel()


def _summary(run: SwarmRun) -> dict[str, Any]:
    out: dict[str, Any] = {"id": run.swarm.id, "goal": run.goal, "status": run.status,
                           "created": run.created, "finished": run.finished}
    if run.error:
        out["error"] = run.error
    return out


def _model_name(agent: Any) -> str:
    llm = agent.llm
    return str(getattr(llm, "model", None) or getattr(llm, "name", None) or type(llm).__name__)


def _session_row(s: Session) -> dict[str, Any]:
    return {"id": s.id, "role": s.role, "turns": sum(1 for m in s.history if m.author == "user"),
            "messages": len(s.history)}


def install(service: Any, ctx: ServiceContext, admin_token: str) -> SwarmRuns:
    """Add the admin routes to a FastAPI *service*.  Returns the swarm run table (for shutdown)."""
    from fastapi import APIRouter, Depends, Header, HTTPException, Query
    from fastapi.responses import JSONResponse, StreamingResponse
    from pydantic import BaseModel, Field

    runs = SwarmRuns(ctx)

    def auth(authorization: str = Header(default="")) -> None:
        if not hmac.compare_digest(authorization, f"Bearer {admin_token}"):
            raise HTTPException(401, "unauthorized", headers={"WWW-Authenticate": "Bearer"})

    router = APIRouter(prefix="/v1/admin", tags=["admin"], dependencies=[Depends(auth)])
    app = ctx.app

    # ---------------------------------------------------------------- overview

    @router.get("/info")
    async def info() -> dict[str, Any]:
        import hoppers

        return {
            "version": hoppers.__version__,
            "roles": list(app._agents),
            "default_role": ctx.default_role,
            "draining": ctx.state["draining"],
            "paused": ctx.state["paused"],
            "in_flight": ctx.metrics.in_flight,
            "sessions": len(ctx.sessions) if ctx.store is None else None,
            "swarms_running": runs.running(),
        }

    @router.get("/config")
    async def config() -> dict[str, Any]:
        mem = getattr(app, "_memory", None)
        return {
            "default_role": ctx.default_role,
            **ctx.limits,
            "session_store": type(ctx.store).__name__ if ctx.store is not None else "in-process",
            "memory_store": type(mem.store).__name__ if mem is not None else None,
            "extras": sorted(ctx.extras or {}),
            "queue_backend": getattr(app, "_queue_backend", None),
            "max_steps": getattr(app, "_max_steps", None),
            "concurrency": getattr(app, "_concurrency", None),
            "tool_concurrency": getattr(app, "_tool_concurrency", None),
        }

    @router.get("/stats")
    async def stats() -> dict[str, Any]:
        m = dict(vars(ctx.metrics))
        turns = m["turns_ok"]
        m["mean_turn_seconds"] = m["turn_seconds"] / turns if turns else None
        m["cache_hit_ratio"] = m["cached_tokens"] / m["prompt_tokens"] if m["prompt_tokens"] else None
        return m

    @router.get("/agents")
    async def agents() -> list[dict[str, Any]]:
        return [{"role": r, "instructions": a.instructions, "model": _model_name(a),
                 "final_tools": sorted(a.final_tools)} for r, a in app._agents.items()]

    @router.get("/tools")
    async def tools() -> list[dict[str, Any]]:
        return [{"name": t.name, "description": t.description, "parameters": t.parameters}
                for t in app._tool_list]

    @router.get("/queues")
    async def queues() -> dict[str, Any]:
        return app.snapshot()

    @router.post("/drain")
    async def drain() -> dict[str, Any]:
        """New turns get 503 and ``/readyz`` fails, so a load balancer stops sending traffic."""
        ctx.state["draining"] = True
        return {"draining": True, "in_flight": ctx.metrics.in_flight}

    @router.post("/resume")
    async def resume() -> dict[str, Any]:
        ctx.state["draining"] = False
        return {"draining": False}

    # ---------------------------------------------------------------- sessions

    async def all_sessions() -> list[Session]:
        if ctx.store is None:
            return list(ctx.sessions.values())
        export = getattr(ctx.store, "export_all", None)
        if export is None:
            raise HTTPException(501, "this session store cannot list sessions")
        return [Session.from_dict(d) for d in await export()]

    @router.get("/sessions")
    async def list_sessions(limit: int = Query(100, ge=1, le=1000), offset: int = Query(0, ge=0)) -> dict[str, Any]:
        rows = await all_sessions()
        return {"total": len(rows), "sessions": [_session_row(s) | {"busy": s.id in ctx.busy}
                                                 for s in rows[offset: offset + limit]]}

    async def find(sid: str) -> Session | None:
        if ctx.store is not None:
            return await ctx.store.load(sid)
        return ctx.sessions.get(sid)

    @router.get("/sessions/{sid}")
    async def get_session(sid: str) -> dict[str, Any]:
        s = await find(sid)
        if s is None:
            raise HTTPException(404, "no such session")
        return s.to_dict() | {"busy": sid in ctx.busy, "holder": None}

    @router.delete("/sessions/{sid}")
    async def delete_session(sid: str) -> dict[str, Any]:
        if sid in ctx.busy:
            raise HTTPException(409, "session has a turn running")
        if await find(sid) is None:
            raise HTTPException(404, "no such session")
        if ctx.store is not None:
            await ctx.store.delete(sid)
        else:
            ctx.sessions.pop(sid, None)
        return {"deleted": sid}

    # ------------------------------------------------------------------ memory

    def memory_store() -> Any:
        mem = getattr(app, "_memory", None)
        if mem is None:
            raise HTTPException(404, "this service has no long-term memory")
        return mem.store

    class MemoryText(BaseModel):
        text: str = Field(min_length=1)

    @router.get("/memory/{sid}")
    async def read_memory(sid: str, query: str = "", k: int = Query(4, ge=1, le=50)) -> dict[str, Any]:
        return {"session_id": sid, "results": await memory_store().search(sid, query, k)}

    @router.post("/memory/{sid}", status_code=201)
    async def write_memory(sid: str, body: MemoryText) -> dict[str, Any]:
        await memory_store().add(sid, body.text)
        return {"session_id": sid, "added": True}

    # ------------------------------------------------------------------ swarms

    class BudgetIn(BaseModel):
        max_tokens: int | None = None
        max_cost: float | None = None

    class SwarmIn(BaseModel):
        goal: str = Field(min_length=1)
        roles: list[str] | None = Field(None, description="Worker roles to use; default all of the service's roles")
        budget: BudgetIn | None = None
        sources: list[str] = []
        done_when: str | None = None
        answer_format: str | None = None
        max_agents: int | None = Field(None, ge=1)
        max_tasks: int | None = Field(None, ge=1)
        deadline: float | None = Field(None, gt=0, description="Seconds for the whole run")

    @router.post("/swarms", status_code=202)
    async def start_swarm(body: SwarmIn) -> dict[str, Any]:
        opts = body.model_dump(exclude={"goal", "roles", "budget"})
        budget = body.budget.model_dump(exclude_none=True) if body.budget else None
        try:
            run = runs.start(body.goal, roles=body.roles, budget=budget, **opts)
        except ValueError as e:
            raise HTTPException(400, str(e))
        except RuntimeError as e:
            raise HTTPException(429, str(e))
        return _summary(run)

    def get_run(rid: str) -> SwarmRun:
        run = runs.runs.get(rid)
        if run is None:
            raise HTTPException(404, "no such swarm run")
        return run

    @router.get("/swarms")
    async def list_swarms() -> list[dict[str, Any]]:
        return [_summary(r) for r in runs.runs.values()]

    @router.get("/swarms/{rid}")
    async def swarm_status(rid: str) -> dict[str, Any]:
        run = get_run(rid)
        out = _summary(run) | {"live": run.swarm.status()}
        if run.outcome is not None:
            out["outcome"] = run.outcome
        return out

    @router.post("/swarms/{rid}/cancel")
    async def swarm_cancel(rid: str) -> dict[str, Any]:
        run = get_run(rid)
        run.swarm.cancel()
        return _summary(run)

    @router.get("/swarms/{rid}/events")
    async def swarm_events(rid: str, after: int = Query(0, ge=0)):
        run = get_run(rid)

        async def stream():
            seen = after
            while True:
                for ev in [e for e in list(run.events) if e["n"] > seen]:
                    seen = ev["n"]
                    yield f"data: {json.dumps(ev, default=str)}\n\n"
                if run.status != "running" and seen >= run.seq:
                    yield f"event: end\ndata: {json.dumps({'status': run.status})}\n\n"
                    return
                await asyncio.sleep(0.2)

        return StreamingResponse(stream(), media_type="text/event-stream")

    @router.get("/openapi.json", include_in_schema=False)
    async def schema() -> JSONResponse:
        return JSONResponse(service.openapi())

    service.include_router(router)
    return runs
