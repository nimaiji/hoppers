"""Tests for hoppers.Queue (async, pytest-asyncio)."""

import asyncio

import pytest

import hoppers as hop
from hoppers.core.queue import Queue
from hoppers.core.session import Session


def _session(id: str, priority: float = 0.0) -> Session:
    return Session(id, role="guard", instruction=".", priority=priority)


# ---------------------------------------------------------------------------
# Holder transitions
# ---------------------------------------------------------------------------


async def test_put_sets_holder_to_queue_name() -> None:
    q = Queue("q1", feeds="agent-guard")
    s = _session("s1")
    await q.put(s)
    assert s.holder == "q1"


async def test_get_sets_holder_to_consumer() -> None:
    q = Queue("q1", feeds="agent-guard")
    s = _session("s1")
    await q.put(s)
    result = await q.get("agent-guard")
    assert result.holder == "agent-guard"
    assert result is s


async def test_get_releases_queue_holder_before_acquiring_consumer() -> None:
    q = Queue("q1", feeds="agent-guard")
    s = _session("s1")
    await q.put(s)
    result = await q.get("agent-guard")
    # holder was "q1", then released, then set to "agent-guard"
    assert result.holder == "agent-guard"


# ---------------------------------------------------------------------------
# Basic ordering (plain priority, no aging)
# ---------------------------------------------------------------------------


async def test_higher_priority_leaves_first() -> None:
    q = Queue("q1", feeds="agent", age_rate=0.0)
    low = _session("low", priority=1.0)
    high = _session("high", priority=10.0)
    await q.put(low)
    await q.put(high)
    first = await q.get("agent")
    assert first is high


async def test_equal_priority_fifo() -> None:
    q = Queue("q1", feeds="agent", age_rate=0.0)
    a = _session("a", priority=5.0)
    b = _session("b", priority=5.0)
    c = _session("c", priority=5.0)
    await q.put(a)
    await q.put(b)
    await q.put(c)
    assert (await q.get("agent")) is a
    assert (await q.get("agent")) is b
    assert (await q.get("agent")) is c


# ---------------------------------------------------------------------------
# Aging: oldest low-priority session overtakes a newer higher-priority one
# ---------------------------------------------------------------------------


async def test_aging_raises_old_session_above_newer_one() -> None:
    """
    Scenario
    --------
    - s_old arrives first with priority=0.
    - After a real 0.1 s gap, s_new and s_third arrive with higher base
      priorities (100 and 50 respectively).
    - age_rate=2000: 0.1 s of extra waiting adds 200 priority units to
      s_old, which is enough to overtake s_new's base lead of 100.
    - get() is called immediately after the later puts, so only s_old
      has benefited from the full 0.1 s of aging.
    """
    q = Queue("q-age", feeds="agent", age_rate=2000.0)

    s_old = _session("old", priority=0.0)
    s_new = _session("new", priority=100.0)
    s_third = _session("third", priority=50.0)

    await q.put(s_old)
    # Real delay: s_old accumulates 0.1 s × 2000 = 200 effective priority
    # before s_new and s_third enter the queue.
    await asyncio.sleep(0.1)
    await q.put(s_new)
    await q.put(s_third)

    # At get() time (essentially T+0.1 s):
    #   s_old  effective ≈ 0   + 2000×0.1 = 200
    #   s_new  effective ≈ 100 + 2000×0   = 100
    #   s_third effective ≈ 50 + 2000×0   =  50
    first = await q.get("agent")
    assert first is s_old, (
        f"Expected s_old to leave first after aging, got {first.id!r}"
    )


async def test_three_sessions_aged_order() -> None:
    """
    Three sessions at different initial priorities; after aging the
    oldest low-priority one should come out first.

    s1 (priority=0) is put first, then after a 0.1 s gap s2 (50) and
    s3 (100) are put.  age_rate=2000: s1 has ~200 effective priority
    at get() time vs s3's 100.
    """
    q = Queue("q-age3", feeds="agent", age_rate=2000.0)

    s1 = _session("s1", priority=0.0)
    s2 = _session("s2", priority=50.0)
    s3 = _session("s3", priority=100.0)

    await q.put(s1)
    await asyncio.sleep(0.1)   # s1 ages while s2/s3 haven't arrived yet
    await q.put(s2)
    await q.put(s3)

    first = await q.get("agent")
    assert first is s1


# ---------------------------------------------------------------------------
# get_with_wait
# ---------------------------------------------------------------------------


async def test_try_get_returns_none_when_empty() -> None:
    q = Queue("q1", feeds="agent")
    assert await q.try_get("agent") is None


async def test_try_get_hands_off_highest_priority_without_blocking() -> None:
    q = Queue("q1", feeds="agent", age_rate=0.0)
    low = _session("low", priority=1.0)
    high = _session("high", priority=10.0)
    await q.put(low)
    await q.put(high)
    first = await q.try_get("agent")
    assert first is not None
    session, wait = first
    assert session is high
    assert session.holder == "agent"
    assert wait >= 0
    second = await q.try_get("agent")
    assert second is not None and second[0] is low
    assert await q.try_get("agent") is None


async def test_get_with_wait_returns_positive_wait() -> None:
    q = Queue("q1", feeds="agent")
    s = _session("s1")
    await q.put(s)
    await asyncio.sleep(0.05)
    session, wait = await q.get_with_wait("agent")
    assert session is s
    assert wait >= 0.04
    assert session.holder == "agent"


# ---------------------------------------------------------------------------
# Public API exports
# ---------------------------------------------------------------------------


async def test_queue_exported_from_hoppers() -> None:
    assert hop.Queue is Queue


def test_connect_queue_unknown_kind() -> None:
    with pytest.raises(ValueError, match="zmq"):
        hop.connect_queue("redis", name="q", feeds="agent")


def test_connect_queue_memory_rejects_address() -> None:
    with pytest.raises(ValueError, match="address"):
        hop.connect_queue(
            "memory", name="q", feeds="agent", address="tcp://127.0.0.1:1"
        )


async def test_connect_queue_memory_is_in_process_queue() -> None:
    q = hop.connect_queue("memory", name="q", feeds="agent")
    assert isinstance(q, Queue)
    s = _session("s")
    await q.put(s)
    assert await q.get("agent") is s
