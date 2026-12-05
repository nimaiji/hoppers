"""Tests for hoppers.App runtime."""

from __future__ import annotations

import asyncio

import pytest
from hoppers.core.message import Message as HopMessage
from hoppers.llm import Reply
from hoppers.tools import tool

import hoppers as hop
from hoppers.core.agent import Agent
from hoppers.core.app import App, Event, Result
from hoppers.core.prompt import Compacting
from hoppers.memory import InMemoryStore, Memory
from hoppers.tools import ToolResult
from tests.fakes import FakeChatModel, HashEmbedder, ai


@tool
def speak(text: str) -> str:
    """Say something out loud."""
    return f"said:{text}"


@tool
def always_fails(x: str) -> str:
    """Always raises."""
    raise RuntimeError(f"boom:{x}")


def _agent(instructions: str, responses: list[Reply]) -> tuple[Agent, FakeChatModel]:
    fake = FakeChatModel(responses=responses)
    return Agent(instructions, llm=fake), fake


# ---------------------------------------------------------------------------
# Tool call then stop
# ---------------------------------------------------------------------------


async def test_tool_call_then_stop_puts_result_in_history() -> None:
    tool_call_msg = ai(
        content="",
        tool_calls=[
            {"name": "speak", "args": {"text": "halt"}, "id": "tc1", "type": "tool_call"}
        ],
    )
    final_msg = ai(content="Standing down.")
    agent, fake = _agent("You are a guard.", [tool_call_msg, final_msg])

    async with App(agents={"guard": agent}, tools=[speak], max_steps=5) as app:
        npc = app.session("npc-1", role="guard", instruction="Watch the gate.")
        result = await app.submit(npc, "A stranger approaches")

    assert result.reason == "no_tool_call"
    assert result.response.content == "Standing down."
    assert npc.holder is None

    # Second model call must include the tool message with the tool output.
    assert len(fake.calls) == 2
    second_call = fake.calls[1]
    tool_msgs = [m for m in second_call.messages if m.author == "tool"]
    assert len(tool_msgs) == 1
    assert "said:halt" in tool_msgs[0].content


async def test_holder_cleared_after_submit() -> None:
    agent, _ = _agent("Role.", [ai(content="ok")])
    async with App(agents={"guard": agent}) as app:
        npc = app.session("n", role="guard", instruction=".")
        await app.submit(npc, "hi")
    assert npc.holder is None


# ---------------------------------------------------------------------------
# Role change
# ---------------------------------------------------------------------------


async def test_change_role_routes_to_other_agent() -> None:
    guard_call = ai(
        content="",
        tool_calls=[
            {
                "name": "change_role",
                "args": {"role": "merchant"},
                "id": "tc-role",
                "type": "tool_call",
            }
        ],
    )
    merchant_reply = ai(content="Welcome to my shop.")
    guard, guard_fake = _agent("You are a town guard.", [guard_call])
    merchant, merchant_fake = _agent("You are a market merchant.", [merchant_reply])

    events: list[Event] = []
    async with App(
        agents={"guard": guard, "merchant": merchant}, max_steps=5
    ) as app:
        npc = app.session("npc-2", role="guard", instruction="Keeps watch.")
        async for event in app.stream(npc, "I want to buy something"):
            events.append(event)

    assert npc.role == "merchant"
    assert any(e.kind == "role_change" for e in events)
    assert merchant_fake.calls, "merchant agent should have been called"
    # Merchant's instructions must be first in the prompt.
    first = merchant_fake.calls[0].system[0]
    assert first == "You are a market merchant."
    assert guard_fake.calls  # guard was called first


# ---------------------------------------------------------------------------
# Step limit
# ---------------------------------------------------------------------------


async def test_step_limit_ends_turn() -> None:
    always_tool = ai(
        content="",
        tool_calls=[
            {"name": "speak", "args": {"text": "again"}, "id": "tc", "type": "tool_call"}
        ],
    )
    # Script more responses than max_steps so the limit is what stops us.
    responses = [always_tool for _ in range(10)]
    agent, fake = _agent("Role.", responses)

    async with App(
        agents={"guard": agent}, tools=[speak], max_steps=3
    ) as app:
        npc = app.session("n", role="guard", instruction=".")
        result = await app.submit(npc, "loop")

    assert result.reason == "step_limit"
    assert len(fake.calls) == 3


async def test_step_limit_keeps_history_valid_for_next_submit() -> None:
    calls = [
        {"name": "speak", "args": {"text": "a"}, "id": "c1", "type": "tool_call"},
        {"name": "speak", "args": {"text": "b"}, "id": "c2", "type": "tool_call"},
    ]
    agent, fake = _agent(
        "Role.", [ai(content="", tool_calls=calls), ai(content="done")]
    )

    async with App(agents={"guard": agent}, tools=[speak], max_steps=1) as app:
        npc = app.session("n", role="guard", instruction=".")
        first = await app.submit(npc, "loop")
        assert first.reason == "step_limit"
        await app.submit(npc, "again")

    msgs = fake.calls[1].messages
    for call_id in ("c1", "c2"):
        assert any(
            m.author == "tool" and m.tool_call_id == call_id and m.failed
            for m in msgs
        )


# ---------------------------------------------------------------------------
# Stream event order
# ---------------------------------------------------------------------------


async def test_stream_event_order() -> None:
    tool_call_msg = ai(
        content="calling",
        tool_calls=[
            {"name": "speak", "args": {"text": "hi"}, "id": "tc1", "type": "tool_call"}
        ],
    )
    final_msg = ai(content="done")
    agent, _ = _agent("Role.", [tool_call_msg, final_msg])

    kinds: list[str] = []
    async with App(agents={"guard": agent}, tools=[speak]) as app:
        npc = app.session("n", role="guard", instruction=".")
        async for event in app.stream(npc, "go"):
            kinds.append(event.kind)

    assert "model_output" in kinds
    assert "tool_result" in kinds
    assert kinds[-1] == "end"
    # model_output before tool_result before end
    assert kinds.index("model_output") < kinds.index("tool_result") < kinds.index("end")


# ---------------------------------------------------------------------------
# Compaction writes to memory on end
# ---------------------------------------------------------------------------


async def test_compacting_writes_summary_on_end() -> None:
    store = InMemoryStore(HashEmbedder())
    memory = Memory(store)

    def summarizer(prev: str, msgs: list) -> str:  # noqa: ARG001
        return "SUMMARY_OF_SESSION"

    policy = Compacting(threshold=0, summarizer=summarizer, keep_recent=0)
    agent, _ = _agent("Role.", [ai(content="bye")])

    async with App(
        agents={"guard": agent},
        memory=memory,
        memory_policy=policy,
    ) as app:
        npc = app.session("npc-mem", role="guard", instruction=".")
        # Seed history so compacting has something to fold after the turn.
        npc.history.append(HopMessage(author="user", content="old"))
        npc.history.append(HopMessage(author="agent", content="older"))
        await app.submit(npc, "final")

    # After end, the summary should be readable from long-term memory.
    slice_ = await memory.read(npc, "SUMMARY")
    assert "SUMMARY_OF_SESSION" in slice_


# ---------------------------------------------------------------------------
# Failing tool still finishes the turn
# ---------------------------------------------------------------------------


async def test_failing_tool_becomes_error_tool_message() -> None:
    tool_call_msg = ai(
        content="",
        tool_calls=[
            {
                "name": "always_fails",
                "args": {"x": "x"},
                "id": "tc-fail",
                "type": "tool_call",
            }
        ],
    )
    final_msg = ai(content="recovered")
    agent, fake = _agent("Role.", [tool_call_msg, final_msg])

    async with App(agents={"guard": agent}, tools=[always_fails]) as app:
        npc = app.session("n", role="guard", instruction=".")
        result = await app.submit(npc, "try")

    assert result.reason == "no_tool_call"
    assert result.response.content == "recovered"
    second = fake.calls[1]
    errs = [
        m
        for m in second.messages
        if m.author == "tool" and m.failed
    ]
    assert errs
    assert "boom" in errs[0].content


# ---------------------------------------------------------------------------
# Application change_role
# ---------------------------------------------------------------------------


async def test_app_change_role_while_idle() -> None:
    guard, _ = _agent("Guard.", [ai(content="g")])
    merchant, _ = _agent("Merchant.", [ai(content="m")])
    async with App(agents={"guard": guard, "merchant": merchant}) as app:
        npc = app.session("n", role="guard", instruction="old")
        await app.change_role(npc, "merchant", instruction="new")
        assert npc.role == "merchant"
        assert npc.instruction == "new"


async def test_submit_held_session_raises() -> None:
    agent, _ = _agent("Role.", [ai(content="ok")])
    async with App(agents={"guard": agent}) as app:
        npc = app.session("n", role="guard", instruction=".")
        npc.acquire("elsewhere")
        with pytest.raises(RuntimeError, match="already held"):
            await app.submit(npc, "hi")


# ---------------------------------------------------------------------------
# Exports
# ---------------------------------------------------------------------------


def test_app_exported() -> None:
    assert hop.App is App
    assert hop.Event is Event
    assert hop.Result is Result


# ---------------------------------------------------------------------------
# Queue technologies
# ---------------------------------------------------------------------------


def test_unknown_queue_kind_raises() -> None:
    agent, _ = _agent("Role.", [])
    with pytest.raises(ValueError, match="zmq"):
        App(agents={"guard": agent}, queue="redis")


def test_memory_queue_rejects_address() -> None:
    agent, _ = _agent("Role.", [])
    with pytest.raises(ValueError, match="address"):
        App(agents={"guard": agent}, queue_address="tcp://127.0.0.1:9")


async def test_zmq_app_runs_a_turn_on_the_original_session() -> None:
    agent, _ = _agent("Role.", [ai(content="ok")])
    async with App(agents={"guard": agent}, queue="zmq") as app:
        assert app.queue_endpoint is not None
        assert app.queue_endpoint.startswith("tcp://")
        npc = app.session("n", role="guard", instruction=".")
        result = await asyncio.wait_for(app.submit(npc, "hi"), timeout=5)
    assert result.response.content == "ok"
    assert result.session is npc
    assert npc.holder is None


async def test_zmq_tool_call_then_stop_puts_result_in_history() -> None:
    tool_call_msg = ai(
        content="",
        tool_calls=[
            {"name": "speak", "args": {"text": "halt"}, "id": "tc1", "type": "tool_call"}
        ],
    )
    final_msg = ai(content="Standing down.")
    agent, fake = _agent("You are a guard.", [tool_call_msg, final_msg])

    async with App(
        agents={"guard": agent}, tools=[speak], max_steps=5, queue="zmq"
    ) as app:
        npc = app.session("npc-z", role="guard", instruction="Watch the gate.")
        result = await asyncio.wait_for(
            app.submit(npc, "A stranger approaches"), timeout=5
        )

    assert result.reason == "no_tool_call"
    assert result.session is npc
    second_call = fake.calls[1]
    tool_msgs = [m for m in second_call.messages if m.author == "tool"]
    assert len(tool_msgs) == 1
    assert "said:halt" in tool_msgs[0].content


async def test_zmq_change_role_routes_to_other_agent() -> None:
    guard_call = ai(
        content="",
        tool_calls=[
            {
                "name": "change_role",
                "args": {"role": "merchant"},
                "id": "tc-role",
                "type": "tool_call",
            }
        ],
    )
    merchant_reply = ai(content="Welcome to my shop.")
    guard, _guard_fake = _agent("You are a town guard.", [guard_call])
    merchant, merchant_fake = _agent("You are a market merchant.", [merchant_reply])

    async with App(
        agents={"guard": guard, "merchant": merchant}, max_steps=5, queue="zmq"
    ) as app:
        npc = app.session("npc-2", role="guard", instruction="Keeps watch.")
        result = await asyncio.wait_for(
            app.submit(npc, "I want to buy something"), timeout=5
        )

    assert result.session is npc
    assert npc.role == "merchant"
    assert merchant_fake.calls
    first = merchant_fake.calls[0].system[0]
    assert first == "You are a market merchant."


# ---------------------------------------------------------------------------
# Batch LLM calls
# ---------------------------------------------------------------------------


def test_batch_size_must_be_positive() -> None:
    agent, _ = _agent("Role.", [])
    with pytest.raises(ValueError, match="batch_size"):
        App(agents={"guard": agent}, batch_size=0)


async def test_single_session_stays_a_streamed_call() -> None:
    agent, fake = _agent("Role.", [ai(content="only")])
    async with App(agents={"guard": agent}, batch_size=8) as app:
        npc = app.session("n", role="guard", instruction=".")
        result = await app.submit(npc, "hi")
    assert result.response.content == "only"
    assert fake.batch_sizes == []
    assert result.record.llm_steps[0].batch_size == 1


async def test_batch_sends_waiting_sessions_in_one_call() -> None:
    responses = [ai(content=f"r{i}") for i in range(3)]
    agent, fake = _agent("Role.", responses)
    async with App(agents={"guard": agent}, batch_size=8) as app:
        sessions = [
            app.session(f"n{i}", role="guard", instruction=".") for i in range(3)
        ]
        results = await asyncio.gather(
            *[app.submit(session, f"in-{session.id}") for session in sessions]
        )

    assert fake.batch_sizes == [3]
    assert len(fake.calls) == 3
    by_id = {result.session.id: result.response.content for result in results}
    assert by_id == {"n0": "r0", "n1": "r1", "n2": "r2"}
    assert all(result.record.llm_steps[0].batch_size == 3 for result in results)
    # Each prompt carried its own new input.
    sent = [call.messages[-1].content for call in fake.calls]
    assert sent == ["in-n0", "in-n1", "in-n2"]


async def test_batch_respects_priority_order() -> None:
    agent, fake = _agent(
        "Role.",
        [ai(content="first-out"), ai(content="second-out")],
    )
    async with App(agents={"guard": agent}, batch_size=4) as app:
        low = app.session("low", role="guard", instruction=".", priority=0)
        high = app.session("high", role="guard", instruction=".", priority=10)
        results = await asyncio.gather(
            app.submit(low, "low-in"),
            app.submit(high, "high-in"),
        )

    assert fake.batch_sizes == [2]
    by_id = {result.session.id: result.response.content for result in results}
    assert by_id["high"] == "first-out"
    assert by_id["low"] == "second-out"


async def test_batch_size_caps_how_many_leave_together() -> None:
    responses = [ai(content=f"r{i}") for i in range(3)]
    agent, fake = _agent("Role.", responses)
    async with App(agents={"guard": agent}, batch_size=2) as app:
        sessions = [
            app.session(f"n{i}", role="guard", instruction=".") for i in range(3)
        ]
        results = await asyncio.gather(
            *[app.submit(session, "x") for session in sessions]
        )

    assert fake.batch_sizes == [2]
    assert {result.response.content for result in results} == {"r0", "r1", "r2"}


async def test_batch_wait_picks_up_a_session_that_arrives_late() -> None:
    agent, fake = _agent(
        "Role.",
        [ai(content="first"), ai(content="second")],
    )
    async with App(agents={"guard": agent}, batch_size=4, batch_wait=0.4) as app:
        early = app.session("early", role="guard", instruction=".")
        late = app.session("late", role="guard", instruction=".")

        async def _late() -> Result:
            await asyncio.sleep(0.05)
            return await app.submit(late, "late-in")

        early_result, late_result = await asyncio.wait_for(
            asyncio.gather(app.submit(early, "early-in"), _late()),
            timeout=2,
        )

    assert fake.batch_sizes == [2]
    assert early_result.response.content == "first"
    assert late_result.response.content == "second"


async def test_batch_one_failure_does_not_drop_the_others() -> None:
    class _Flaky(FakeChatModel):
        async def batch(self, prompts, tools=()):
            outputs = await FakeChatModel.batch(self, prompts, tools)
            outputs[1] = RuntimeError("nope")
            return outputs

    fake = _Flaky(
        responses=[
            ai(content="ok-0"),
            ai(content="ok-1"),
            ai(content="ok-2"),
        ]
    )
    agent = hop.Agent("Role.", llm=fake)
    async with App(agents={"guard": agent}, batch_size=8) as app:
        sessions = [
            app.session(f"n{i}", role="guard", instruction=".") for i in range(3)
        ]
        outcomes = await asyncio.gather(
            *[app.submit(session, "x") for session in sessions],
            return_exceptions=True,
        )

    assert outcomes[0].response.content == "ok-0"  # type: ignore[union-attr]
    assert isinstance(outcomes[1], RuntimeError)
    assert "nope" in str(outcomes[1])
    assert outcomes[2].response.content == "ok-2"  # type: ignore[union-attr]


async def test_batch_tool_call_still_returns_to_its_own_session() -> None:
    tool_call = ai(
        content="",
        tool_calls=[
            {"name": "speak", "args": {"text": "halt"}, "id": "tc1", "type": "tool_call"}
        ],
    )
    responses = [
        ai(content="left"),
        tool_call,
        ai(content="right"),
        ai(content="after-tool"),
    ]
    agent, fake = _agent("Role.", responses)
    async with App(
        agents={"guard": agent}, tools=[speak], batch_size=8, max_steps=4
    ) as app:
        sessions = [
            app.session(f"n{i}", role="guard", instruction=".") for i in range(3)
        ]
        results = await asyncio.gather(
            *[app.submit(session, "x") for session in sessions]
        )

    by_id = {result.session.id: result for result in results}
    assert by_id["n0"].response.content == "left"
    assert by_id["n1"].response.content == "after-tool"
    assert by_id["n2"].response.content == "right"
    tool_msgs = [
        message
        for call in fake.calls
        for message in call.messages
        if message.author == "tool"
    ]
    assert len(tool_msgs) == 1
    assert "said:halt" in tool_msgs[0].content
