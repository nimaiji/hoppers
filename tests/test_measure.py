"""Tests for hoppers measurement records filled by the App runtime."""

from __future__ import annotations


import hoppers as hop
from hoppers.core.agent import Agent
from hoppers.core.app import App
from hoppers.core.measure import Baseline, Measurement, TurnRecord, extract_tokens
from hoppers.llm import Reply
from hoppers.tools import tool
from tests.fakes import FakeChatModel, ai


@tool
def speak(text: str) -> str:
    """Say something."""
    return f"said:{text}"


def _agent(responses: list[Reply]) -> Agent:
    return Agent("Role.", llm=FakeChatModel(responses=responses))


# ---------------------------------------------------------------------------
# Local timings filled; tokens empty without usage
# ---------------------------------------------------------------------------


async def test_turn_record_fills_local_timings() -> None:
    tool_call = ai(
        content="x",
        tool_calls=[
            {"name": "speak", "args": {"text": "hi"}, "id": "tc1", "type": "tool_call"}
        ],
    )
    final = ai(content="done")
    agent = _agent([tool_call, final])

    async with App(agents={"guard": agent}, tools=[speak]) as app:
        npc = app.session("n", role="guard", instruction=".")
        result = await app.submit(npc, "go")

    rec = result.record
    assert isinstance(rec, TurnRecord)
    assert rec.time_to_decision is not None and rec.time_to_decision >= 0
    assert rec.llm_steps, "expected at least one LLM step"
    for step in rec.llm_steps:
        assert step.queue_wait >= 0
        assert step.time_to_first_output >= 0
        assert step.duration >= 0
        # Fake responses carry no usage → tokens are None
        assert step.prompt_tokens is None
        assert step.cached_tokens is None
    assert rec.tool_runs, "expected a tool run"
    for run in rec.tool_runs:
        assert run.queue_wait >= 0
        assert run.latency >= 0
        assert run.name == "speak"
        assert not run.failed
    assert rec.prompt_tokens is None
    assert rec.cached_tokens is None
    assert rec.queue_wait >= 0


async def test_tokens_filled_when_usage_present() -> None:
    tool_call = ai(
        content="",
        tool_calls=[
            {"name": "speak", "args": {"text": "hi"}, "id": "tc1", "type": "tool_call"}
        ],
        prompt_tokens=10,
        cached_tokens=4,
    )
    final = ai(
        content="done",
        prompt_tokens=20,
        cached_tokens=8,
    )
    agent = _agent([tool_call, final])

    async with App(agents={"guard": agent}, tools=[speak]) as app:
        npc = app.session("n", role="guard", instruction=".")
        result = await app.submit(npc, "go")

    assert result.record.llm_steps[0].prompt_tokens == 10
    assert result.record.llm_steps[0].cached_tokens == 4
    assert result.record.llm_steps[1].prompt_tokens == 20
    assert result.record.llm_steps[1].cached_tokens == 8
    assert result.record.prompt_tokens == 30
    assert result.record.cached_tokens == 12


# ---------------------------------------------------------------------------
# extract_tokens helper
# ---------------------------------------------------------------------------


def test_extract_tokens_no_usage() -> None:
    assert extract_tokens(ai(content="x")) == (None, None)


def test_extract_tokens_with_usage() -> None:
    msg = ai(
        content="x",
        prompt_tokens=5,
        cached_tokens=2,
    )
    assert extract_tokens(msg) == (5, 2)


# ---------------------------------------------------------------------------
# Enums exist for the harness
# ---------------------------------------------------------------------------


def test_baseline_and_measurement_enums() -> None:
    assert Baseline.PREFIX_CACHE_OFF.value == "prefix_cache_off"
    assert Measurement.ROLE_CHANGE.value == "role_change"


def test_turn_record_exported() -> None:
    assert hop.TurnRecord is TurnRecord
