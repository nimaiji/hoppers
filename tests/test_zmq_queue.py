"""Tests for the ZeroMQ queue backend."""

import asyncio

import pytest

import hoppers as hop
from hoppers.core.message import Message
from hoppers.core.session import Session
from hoppers.core.zmq_queue import ZmqBroker, ZmqQueue


def _session(id: str, priority: float = 0.0) -> Session:
    return Session(id, role="guard", instruction="watch", priority=priority)


async def test_try_get_returns_none_then_the_waiting_session() -> None:
    q = hop.connect_queue("zmq", name="q", feeds="agent", age_rate=0.0)
    try:
        assert await asyncio.wait_for(q.try_get("agent"), timeout=2) is None
        s = _session("s1")
        await q.put(s)
        got = await asyncio.wait_for(q.try_get("agent"), timeout=2)
        assert got is not None
        assert got[0] is s
        assert got[0].holder == "agent"
        assert await asyncio.wait_for(q.try_get("agent"), timeout=2) is None
    finally:
        await q.aclose()


async def test_same_process_get_returns_the_original_session() -> None:
    q = hop.connect_queue("zmq", name="q", feeds="agent", age_rate=0.0)
    s = _session("s1")
    s.history.append(Message(author="user", content="hi"))
    try:
        await q.put(s)
        got = await asyncio.wait_for(q.get("agent"), timeout=2)
        assert got is s
        assert got.holder == "agent"
        assert got.history[0].content == "hi"
    finally:
        await q.aclose()


async def test_higher_priority_leaves_first() -> None:
    q = ZmqQueue(
        "q",
        "agent",
        broker=ZmqBroker(),
        age_rate=0.0,
    )
    low = _session("low", priority=1.0)
    high = _session("high", priority=10.0)
    try:
        await q.put(low)
        await q.put(high)
        first = await asyncio.wait_for(q.get("agent"), timeout=2)
        assert first is high
    finally:
        await q.aclose()


async def test_equal_priority_is_fifo() -> None:
    q = hop.connect_queue("zmq", name="q", feeds="agent", age_rate=0.0)
    sessions = [_session(name, priority=5.0) for name in ("a", "b", "c")]
    try:
        for s in sessions:
            await q.put(s)
        for s in sessions:
            assert await asyncio.wait_for(q.get("agent"), timeout=2) is s
    finally:
        await q.aclose()


async def test_aging_raises_old_session_above_newer_one() -> None:
    q = hop.connect_queue("zmq", name="q-age", feeds="agent", age_rate=2000.0)
    old = _session("old", priority=0.0)
    new = _session("new", priority=100.0)
    try:
        await q.put(old)
        await asyncio.sleep(0.1)
        await q.put(new)
        first = await asyncio.wait_for(q.get("agent"), timeout=2)
        assert first is old
    finally:
        await q.aclose()


async def test_two_queues_on_one_broker_stay_independent() -> None:
    broker = ZmqBroker()
    a = ZmqQueue("a", "a", broker=broker, age_rate=0.0)
    b = ZmqQueue("b", "b", broker=broker, age_rate=0.0)
    sa = _session("sa")
    sb = _session("sb")
    try:
        await a.put(sa)
        await b.put(sb)
        assert await asyncio.wait_for(b.get("b"), timeout=2) is sb
        assert await asyncio.wait_for(a.get("a"), timeout=2) is sa
    finally:
        await a.aclose()
        await b.aclose()


async def test_remote_client_gets_a_copy_and_can_put_it_back() -> None:
    broker = ZmqBroker()
    owner = ZmqQueue("q", "agent", broker=broker, age_rate=0.0)
    original = _session("npc")
    original.history.append(Message(author="user", content="hi"))
    client: ZmqQueue | None = None
    try:
        await owner.put(original)
        assert broker.endpoint is not None
        client = ZmqQueue("q", "agent", address=broker.endpoint, age_rate=0.0)
        got = await asyncio.wait_for(client.get("worker"), timeout=2)
        assert got is not original
        assert got.id == "npc"
        assert got.holder == "worker"
        assert got.history[0].content == "hi"
        # The sender's object stays held until this process takes it back.
        assert original.holder == "q"

        got.release()
        got.history.append(Message(author="user", content="from-remote"))
        await client.put(got)

        returned = await asyncio.wait_for(owner.get("agent"), timeout=2)
        assert returned is original
        assert returned.holder == "agent"
        assert [m.content for m in returned.history] == ["hi", "from-remote"]
    finally:
        if client is not None:
            await client.aclose()
        await owner.aclose()


def test_connect_queue_rejects_address_and_broker_together() -> None:
    broker = ZmqBroker()
    with pytest.raises(ValueError, match="not both"):
        hop.connect_queue(
            "zmq",
            name="q",
            feeds="agent",
            address="tcp://127.0.0.1:1",
            broker=broker,
        )


def test_zmq_types_are_exported() -> None:
    assert hop.ZmqQueue is ZmqQueue
    assert hop.ZmqBroker is ZmqBroker
    assert hop.connect_queue is not None
