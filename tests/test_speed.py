"""Tests for the runtime speed work: concurrency, queue heap, zmq stubs, retries."""

from __future__ import annotations

import asyncio
import random
import time
from typing import Any, Sequence

import httpx
import pytest

import hoppers as hop
from hoppers.core.agent import Agent
from hoppers.core.app import App
from hoppers.core.message import Message
from hoppers.core.queue import Queue
from hoppers.core.session import Session
from hoppers.core.zmq_queue import ZmqBroker, ZmqQueue
from hoppers.llm import ChatModel, Reply
from hoppers.providers.openai import OpenAIChat
from hoppers.tools import tool


class SlowModel(ChatModel):
    """Answers after a fixed delay; a reply may ask for one tool call."""

    provider = "slow"

    def __init__(self, delay: float, tool_name: str | None = None) -> None:
        super().__init__("slow")
        self.delay = delay
        self.tool_name = tool_name
        self.in_flight = 0
        self.peak = 0

    async def complete(self, prompt: Any, tools: Sequence[Any] = ()) -> Reply:
        self.in_flight += 1
        self.peak = max(self.peak, self.in_flight)
        try:
            await asyncio.sleep(self.delay)
        finally:
            self.in_flight -= 1
        # Ask for the tool once, then answer.
        already = any(m.author == "tool" for m in prompt.messages)
        if self.tool_name and not already:
            return Reply.text("", [hop.ToolCall(name=self.tool_name, args={})])
        return Reply.text("done")


async def _run(app: App, n: int) -> float:
    sessions = [app.session(f"s{i}", role="npc", instruction=".") for i in range(n)]
    t0 = time.monotonic()
    await asyncio.gather(*[app.submit(s, "go") for s in sessions])
    return time.monotonic() - t0


async def test_model_calls_run_concurrently_per_role() -> None:
    model = SlowModel(0.05)
    async with App({"npc": Agent("npc", llm=model)}, concurrency=16) as app:
        elapsed = await _run(app, 10)
    assert model.peak == 10
    assert elapsed < 0.25  # serial would be about 0.5 s


async def test_concurrency_one_keeps_calls_serial() -> None:
    model = SlowModel(0.02)
    async with App({"npc": Agent("npc", llm=model)}, concurrency=1) as app:
        await _run(app, 5)
    assert model.peak == 1


async def test_concurrency_limit_is_respected() -> None:
    model = SlowModel(0.02)
    async with App({"npc": Agent("npc", llm=model)}, concurrency=3) as app:
        await _run(app, 12)
    assert model.peak == 3


async def test_slow_tool_does_not_block_other_sessions() -> None:
    @tool
    async def wait_a_bit() -> str:
        """Wait."""
        await asyncio.sleep(0.1)
        return "ok"

    model = SlowModel(0.0, tool_name="wait_a_bit")
    async with App(
        {"npc": Agent("npc", llm=model)}, tools=[wait_a_bit], tool_concurrency=16
    ) as app:
        elapsed = await _run(app, 8)
    assert elapsed < 0.4  # serial tool steps would be about 0.8 s


def test_invalid_concurrency_rejected() -> None:
    with pytest.raises(ValueError):
        App({"npc": Agent("npc", llm=SlowModel(0))}, concurrency=0)
    with pytest.raises(ValueError):
        App({"npc": Agent("npc", llm=SlowModel(0))}, tool_concurrency=0)


async def test_default_batch_applies_each_reply_when_it_finishes() -> None:
    class Mixed(ChatModel):
        provider = "mixed"

        async def complete(self, prompt: Any, tools: Sequence[Any] = ()) -> Reply:
            text = prompt.messages[-1].content
            await asyncio.sleep(0.3 if text == "slow" else 0.01)
            return Reply.text(text)

    async with App(
        {"npc": Agent("npc", llm=Mixed("m"))}, batch_size=8, concurrency=1
    ) as app:
        slow = app.session("slow", role="npc", instruction=".")
        fast = app.session("fast", role="npc", instruction=".")
        done: dict[str, float] = {}
        t0 = time.monotonic()

        async def go(s: Session, text: str) -> None:
            await app.submit(s, text)
            done[text] = time.monotonic() - t0

        await asyncio.gather(go(slow, "slow"), go(fast, "fast"))
    assert done["fast"] < 0.15
    assert done["slow"] >= 0.3


async def test_submit_does_not_queue_events() -> None:
    model = SlowModel(0.0)
    async with App({"npc": Agent("npc", llm=model)}) as app:
        s = app.session("a", role="npc", instruction=".")
        await app._start_turn(s, "go", streaming=False)
        state = app._turns["a"]
        await state.future
        assert state.events.empty()
        app._turns.pop("a", None)


async def test_stream_still_yields_end_event() -> None:
    async with App({"npc": Agent("npc", llm=SlowModel(0.0))}) as app:
        s = app.session("a", role="npc", instruction=".")
        kinds = [e.kind async for e in app.stream(s, "go")]
    assert kinds[-1] == "end"


async def test_memory_read_starts_before_the_session_is_taken() -> None:
    started: list[float] = []

    class SlowStore:
        async def add(self, session_id: str, text: str) -> None:
            pass

        async def search(self, session_id: str, query: str, k: int) -> list[str]:
            started.append(time.monotonic())
            await asyncio.sleep(0.05)
            return ["remembered"]

    model = SlowModel(0.05)
    async with App(
        {"npc": Agent("npc", llm=model)},
        memory=hop.Memory(SlowStore()),
        concurrency=1,
    ) as app:
        elapsed = await _run(app, 4)
    # Reads overlap the queue wait: 4 calls of 0.05 s, plus one read up front.
    assert elapsed < 0.4


# ---------------------------------------------------------------------------
# Queue heap: same order as the old full scan
# ---------------------------------------------------------------------------


def _scan_order(entries: list[tuple[float, float, int]], rate: float, now: float) -> list[int]:
    """Reference: pick max(priority + rate * (now - arrival)), FIFO on ties."""
    left = list(entries)
    out: list[int] = []
    while left:
        best = max(left, key=lambda e: (e[0] + rate * (now - e[1]), -e[2]))
        left.remove(best)
        out.append(best[2])
    return out


@pytest.mark.parametrize("rate", [0.0, 1.0, 50.0])
async def test_heap_order_matches_full_scan(rate: float) -> None:
    rng = random.Random(7)
    q = Queue("q", feeds="agent", age_rate=rate)
    entries: list[tuple[float, float, int]] = []
    for i in range(200):
        s = Session(f"s{i}", role="r", instruction=".", priority=float(rng.randint(0, 5)))
        await q.put(s)
        entries.append((s.priority, 0.0, i))
    # Arrival times come from the heap entries themselves.
    arrivals = {e.session.id: e.arrival_time for e in q._heap}
    entries = [(p, arrivals[f"s{i}"], i) for p, _a, i in entries]
    now = time.monotonic()
    expected = _scan_order(entries, rate, now)
    got = []
    while (item := await q.try_get("c")) is not None:
        got.append(int(item[0].id[1:]))
    assert got == expected


# ---------------------------------------------------------------------------
# zmq: in-process puts travel as stubs, remote receivers get the full session
# ---------------------------------------------------------------------------


async def test_zmq_local_put_sends_stub_and_returns_same_object() -> None:
    broker = ZmqBroker()
    q = ZmqQueue("q", "agent", broker=broker, age_rate=0.0)
    try:
        s = Session("a", role="r", instruction=".")
        s.history.append(Message(author="user", content="hello"))
        await q.put(s)
        payload = broker._queues["q"].heap[0].payload
        assert "history" not in payload
        got, _wait = await q.get_with_wait("worker")
        assert got is s
        assert got.holder == "worker"
        assert [m.content for m in got.history] == ["hello"]
    finally:
        await q.aclose()


async def test_zmq_remote_client_gets_full_history_from_local_put() -> None:
    broker = ZmqBroker()
    owner = ZmqQueue("q", "agent", broker=broker, age_rate=0.0)
    client: ZmqQueue | None = None
    try:
        await broker.ensure_serving()
        client = ZmqQueue("q", "agent", address=broker.endpoint, age_rate=0.0)
        s = Session("a", role="r", instruction="x")
        s.history.append(Message(author="user", content="hello"))
        await owner.put(s)
        got, _ = await client.get_with_wait("remote")
        assert got is not s
        assert [m.content for m in got.history] == ["hello"]
        assert got.instruction == "x"
        assert got.holder == "remote"
    finally:
        if client is not None:
            await client.aclose()
        await owner.aclose()


# ---------------------------------------------------------------------------
# HTTP: Retry-After and the per-connection limit
# ---------------------------------------------------------------------------


def _mock(llm: OpenAIChat, handler: Any) -> None:
    transport = httpx.MockTransport(handler)
    llm._http._client = httpx.AsyncClient(
        base_url=llm._http.base_url, transport=transport
    )
    llm._http._loop = asyncio.get_running_loop()


async def test_retry_after_pauses_the_connection() -> None:
    llm = OpenAIChat("m", api_key="k", max_retries=1)
    llm._http._backoff = lambda attempt: asyncio.sleep(0)  # type: ignore[method-assign]
    answers = iter(
        [
            httpx.Response(429, headers={"retry-after": "0.2"}, json={}),
            httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]}),
        ]
    )
    _mock(llm, lambda r: next(answers))
    t0 = time.monotonic()
    assert (await llm.complete("x")).content == "ok"
    assert time.monotonic() - t0 >= 0.2


async def test_max_concurrency_caps_requests_in_flight() -> None:
    llm = OpenAIChat("m", api_key="k", max_concurrency=2)
    in_flight = 0
    peak = 0

    async def handler(r: httpx.Request) -> httpx.Response:
        nonlocal in_flight, peak
        in_flight += 1
        peak = max(peak, in_flight)
        await asyncio.sleep(0.02)
        in_flight -= 1
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    _mock(llm, handler)
    await asyncio.gather(*[llm.complete("x") for _ in range(6)])
    assert peak == 2


async def test_memory_slice_stays_on_turn_message_across_steps() -> None:
    @tool
    def ping() -> str:
        """Ping."""
        return "pong"

    class Store:
        async def add(self, session_id: str, text: str) -> None:
            pass

        async def search(self, session_id: str, query: str, k: int) -> list[str]:
            return ["remembered"]

    class Recorder(SlowModel):
        def __init__(self) -> None:
            super().__init__(0.0, tool_name="ping")
            self.prompts: list[Any] = []

        async def complete(self, prompt: Any, tools: Sequence[Any] = ()) -> Reply:
            self.prompts.append(prompt)
            return await super().complete(prompt, tools)

    model = Recorder()
    async with App({"npc": Agent("npc", llm=model)}, tools=[ping], memory=hop.Memory(Store())) as app:
        s = app.session("a", role="npc", instruction=".")
        s.history.append(Message(author="user", content="before"))
        s.history.append(Message(author="agent", content="ok"))
        await app.submit(s, "go")
    step1, step2 = model.prompts
    assert step1.messages[-1].content == "Relevant memory:\nremembered\n\ngo"
    assert [m.content for m in step2.messages[: len(step1.messages)]] == [
        m.content for m in step1.messages
    ]
    assert s.history[2].content == "go"


# ---------------------------------------------------------------------------
# Connection pools: small pools in turn, and the stream is read to the end
# ---------------------------------------------------------------------------


async def test_requests_rotate_over_small_pools() -> None:
    llm = OpenAIChat("m", api_key="k", max_concurrency=16, connections_per_pool=4)
    try:
        clients = {id(llm._http.client()) for _ in range(8)}
        assert len(clients) == 4
    finally:
        await llm.aclose()


async def test_injected_client_is_used_alone() -> None:
    llm = OpenAIChat("m", api_key="k", max_concurrency=16, connections_per_pool=4)
    llm._http.client()
    _mock(llm, lambda r: httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]}))
    assert (await llm.complete("x")).content == "ok"
    assert {id(llm._http.client()) for _ in range(4)} == {id(llm._http._client)}


async def test_stream_reads_past_done_so_the_connection_is_reused() -> None:
    llm = OpenAIChat("m", api_key="k")
    body = (
        b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n'
        b"data: [DONE]\n\n"
    )
    seen: list[bool] = []

    class Body(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield body
            seen.append(True)  # reached only if the reader keeps going

    _mock(llm, lambda r: httpx.Response(200, stream=Body(), headers={"content-type": "text/event-stream"}))
    chunks = [c async for c in llm.stream("x")]
    assert chunks[-1].reply is not None and chunks[-1].reply.content == "hi"
    assert seen == [True]


@pytest.mark.parametrize("streaming", [False, True])
async def test_refused_connects_are_retried(streaming: bool) -> None:
    llm = OpenAIChat("m", api_key="k", max_retries=0, connect_retries=3)
    refusals = 3

    def handler(r: httpx.Request) -> httpx.Response:
        nonlocal refusals
        if refusals:
            refusals -= 1
            raise httpx.ConnectError("All connection attempts failed", request=r)
        if streaming:
            return httpx.Response(
                200,
                content=b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\ndata: [DONE]\n\n',
                headers={"content-type": "text/event-stream"},
            )
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    _mock(llm, handler)
    if streaming:
        chunks = [c async for c in llm.stream("x")]
        assert chunks[-1].reply.content == "ok"
    else:
        assert (await llm.complete("x")).content == "ok"
    assert refusals == 0


async def test_connect_retries_give_up() -> None:
    llm = OpenAIChat("m", api_key="k", max_retries=0, connect_retries=1)

    def handler(r: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=r)

    _mock(llm, handler)
    with pytest.raises(httpx.ConnectError):
        await llm.complete("x")
