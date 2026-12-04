"""Tests for the visualization module.

Covers:
1. Queue.inspect() — depth, ordering, effective priority with aging.
2. App.snapshot() with no trace — shape of the returned dict.
3. App.snapshot() with a Trace — mid-turn session appears in a worker,
   completed turn appears in stats.
4. HTTP server — GET / returns HTML, GET /snapshot returns valid JSON.
"""

from __future__ import annotations

import asyncio
import json

import pytest
from hoppers.llm import Reply
from hoppers.tools import tool

import hoppers as hop
from hoppers.core.agent import Agent
from hoppers.core.app import App
from hoppers.core.queue import Queue
from hoppers.core.session import Session
from hoppers.visualization.trace import Trace
from tests.fakes import FakeChatModel, ai


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _session(sid: str, role: str = "guard", priority: float = 0.0) -> Session:
    return Session(sid, role=role, instruction=".", priority=priority)


def _agent(responses: list[Reply]) -> Agent:
    return Agent(".", llm=FakeChatModel(responses=responses))


# ===========================================================================
# 1. Queue.inspect()
# ===========================================================================


async def test_inspect_empty_queue() -> None:
    q = Queue("q1", feeds="guard")
    snap = q.inspect()
    assert snap["depth"] == 0
    assert snap["sessions"] == []


async def test_inspect_reports_depth() -> None:
    q = Queue("q1", feeds="guard", age_rate=0.0)
    await q.put(_session("s1"))
    await q.put(_session("s2"))
    snap = q.inspect()
    assert snap["depth"] == 2


async def test_inspect_sessions_sorted_by_effective_priority() -> None:
    q = Queue("q1", feeds="guard", age_rate=0.0)
    await q.put(_session("low",  priority=1.0))
    await q.put(_session("high", priority=5.0))
    snap = q.inspect()
    # Highest effective priority first
    assert snap["sessions"][0]["session_id"] == "high"
    assert snap["sessions"][1]["session_id"] == "low"


async def test_inspect_session_fields() -> None:
    q = Queue("q1", feeds="guard", age_rate=0.0)
    await q.put(_session("s1", priority=3.0))
    s = q.inspect()["sessions"][0]
    assert s["session_id"] == "s1"
    assert s["role"] == "guard"
    assert s["priority"] == 3.0
    assert isinstance(s["age_seconds"], float)
    assert s["effective_priority"] == pytest.approx(3.0, abs=0.05)


async def test_inspect_effective_priority_rises_with_age() -> None:
    """With age_rate=10 and a 50 ms wait, effective priority must exceed base."""
    q = Queue("q1", feeds="guard", age_rate=10.0)
    await q.put(_session("s1", priority=0.0))
    await asyncio.sleep(0.05)
    snap = q.inspect()
    ep = snap["sessions"][0]["effective_priority"]
    # 10 units/s × ≥0.05 s = ≥0.5 above base priority 0.0
    assert ep >= 0.4


async def test_inspect_does_not_remove_sessions() -> None:
    """inspect() must be non-destructive."""
    q = Queue("q1", feeds="guard", age_rate=0.0)
    await q.put(_session("s1"))
    q.inspect()
    q.inspect()
    snap = q.inspect()
    assert snap["depth"] == 1


# ===========================================================================
# 2. App.snapshot() shape (no trace)
# ===========================================================================


async def test_snapshot_shape_no_trace() -> None:
    agent = _agent([ai(content="ok")])
    async with App(agents={"guard": agent}) as app:
        snap = app.snapshot()

    assert "roles" in snap
    assert snap["roles"] == ["guard"]
    assert "queues" in snap
    assert "agent:guard" in snap["queues"]
    assert "tools:guard" in snap["queues"]
    for q in snap["queues"].values():
        assert "depth" in q
        assert "sessions" in q
    assert "in_flight_turns" in snap
    assert "trace" in snap
    assert snap["trace"]["completed_turns"] == 0


# ===========================================================================
# 3. Snapshot with Trace attached
# ===========================================================================


async def test_snapshot_inflight_count() -> None:
    """While a turn is running in_flight_turns reflects that."""
    barrier = asyncio.Event()

    async def slow_tool(x: str) -> str:
        """Slow tool that waits for the test barrier."""
        await barrier.wait()
        return "done"

    tool_call_msg = ai(
        content="",
        tool_calls=[
            {"name": "slow_tool", "args": {"x": "hi"}, "id": "tc1", "type": "tool_call"}
        ],
    )
    final_msg = ai(content="finished")
    @tool
    async def slow_tool(x: str) -> str:  # type: ignore[no-redef]
        """Slow tool that waits for the test barrier."""
        await barrier.wait()
        return "done"

    agent = _agent([tool_call_msg, final_msg])
    trace = Trace()

    async with App(agents={"guard": agent}, tools=[slow_tool]) as app:
        app._trace = trace
        npc = app.session("npc-1", role="guard", instruction=".")

        # Start the turn but don't await it yet
        turn_task = asyncio.create_task(app.submit(npc, "hi"))
        # Give workers a moment to pick up the session
        await asyncio.sleep(0.05)

        snap = app.snapshot()
        # At least 1 turn should be in flight
        assert snap["in_flight_turns"] >= 1

        # Unblock and finish
        barrier.set()
        await turn_task

    snap_after = app.snapshot()
    assert snap_after["trace"]["completed_turns"] == 1


async def test_trace_records_turn_stats() -> None:
    """After a completed turn, stats are non-empty."""
    agent = _agent([ai(content="done")])
    trace = Trace()

    async with App(agents={"guard": agent}) as app:
        app._trace = trace
        npc = app.session("npc-1", role="guard", instruction=".")
        await app.submit(npc, "hello")

    snap = app.snapshot()
    st = snap["trace"]["stats"]
    assert st["count"] == 1
    assert snap["trace"]["completed_turns"] == 1
    assert snap["trace"]["failed_turns"] == 0
    # Queue wait must be a non-negative number
    assert st["avg_queue_wait_ms"] is not None
    assert st["avg_queue_wait_ms"] >= 0.0


async def test_trace_moves_recorded() -> None:
    """on_enqueue must write at least one move entry."""
    agent = _agent([ai(content="hi")])
    trace = Trace()

    async with App(agents={"guard": agent}) as app:
        app._trace = trace
        npc = app.session("npc-1", role="guard", instruction=".")
        await app.submit(npc, "ping")

    moves = app.snapshot()["trace"]["moves"]
    assert len(moves) > 0
    # At least one move should reference our session
    ids = {m["session_id"] for m in moves}
    assert "npc-1" in ids


async def test_snapshot_multiple_roles() -> None:
    """snapshot() lists all role queues even before any sessions arrive."""
    guard    = _agent([ai(content="ok")])
    merchant = _agent([ai(content="ok")])

    async with App(agents={"guard": guard, "merchant": merchant}) as app:
        snap = app.snapshot()

    assert set(snap["roles"]) == {"guard", "merchant"}
    assert "agent:guard"    in snap["queues"]
    assert "tools:guard"    in snap["queues"]
    assert "agent:merchant" in snap["queues"]
    assert "tools:merchant" in snap["queues"]


# ===========================================================================
# 4. HTTP server
# ===========================================================================


async def _http_get(port: int, path: str) -> tuple[int, str, bytes]:
    """Minimal HTTP/1.0 GET.  Returns (status_code, content_type, body)."""
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    try:
        writer.write(
            f"GET {path} HTTP/1.0\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n".encode()
        )
        await writer.drain()
        # The server may send headers and body in separate writes; read to EOF.
        raw = await asyncio.wait_for(reader.read(), timeout=5.0)
    finally:
        writer.close()
        with __import__("contextlib").suppress(Exception):
            await writer.wait_closed()

    head, _, body = raw.partition(b"\r\n\r\n")
    lines = head.decode(errors="replace").splitlines()
    status = int(lines[0].split()[1]) if lines else 0
    ct = ""
    for line in lines[1:]:
        if line.lower().startswith("content-type:"):
            ct = line.split(":", 1)[1].strip()
            break
    return status, ct, body


async def test_http_snapshot_endpoint() -> None:
    from hoppers.visualization.server import serve

    agent = _agent([ai(content="ok")])
    async with App(agents={"guard": agent}) as app:
        async with serve(app, port=0) as url:
            port = int(url.rsplit(":", 1)[-1])
            status, ct, body = await _http_get(port, "/snapshot")

    assert status == 200
    assert "json" in ct.lower()
    data = json.loads(body)
    assert "roles" in data
    assert "queues" in data
    assert "trace" in data


async def test_http_root_serves_html() -> None:
    from hoppers.visualization.server import serve

    agent = _agent([ai(content="ok")])
    async with App(agents={"guard": agent}) as app:
        async with serve(app, port=0) as url:
            port = int(url.rsplit(":", 1)[-1])
            status, ct, body = await _http_get(port, "/")

    assert status == 200
    assert "html" in ct.lower()
    assert b"<html" in body.lower()
    assert b"Hoppers" in body


async def test_http_404_for_unknown_path() -> None:
    from hoppers.visualization.server import serve

    agent = _agent([ai(content="ok")])
    async with App(agents={"guard": agent}) as app:
        async with serve(app, port=0) as url:
            port = int(url.rsplit(":", 1)[-1])
            status, _ct, _body = await _http_get(port, "/does-not-exist")

    assert status == 404


async def test_serve_detaches_trace_on_exit() -> None:
    """After the serve context exits, app._trace must be None."""
    from hoppers.visualization.server import serve

    agent = _agent([ai(content="ok")])
    async with App(agents={"guard": agent}) as app:
        async with serve(app, port=0):
            assert app._trace is not None
        assert app._trace is None
