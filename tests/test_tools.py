"""Tests for hoppers.ToolRegistry and hoppers.ToolResult."""

import asyncio

from enum import Enum
from typing import Literal

import pytest

import hoppers as hop
from hoppers.core.message import ToolCall
from hoppers.core.session import Session
from hoppers.tools import Tool, ToolRegistry, ToolResult, tool


def _session(role: str = "guard", instruction: str = ".") -> Session:
    return Session("s1", role=role, instruction=instruction)


def _tool_call(name: str, args: dict, id: str = "tc-1") -> ToolCall:
    return ToolCall(name=name, args=args, id=id)


# ---------------------------------------------------------------------------
# Helpers: define simple tools for testing
# ---------------------------------------------------------------------------


@tool
def add(a: int, b: int) -> int:
    """Add two numbers."""
    return a + b


@tool
def always_raises(msg: str) -> str:
    """Always raises a ValueError."""
    raise ValueError(msg)


@tool
async def slow_tool(seconds: float) -> str:
    """Sleep and return."""
    await asyncio.sleep(seconds)
    return "done"


# ---------------------------------------------------------------------------
# Success
# ---------------------------------------------------------------------------


async def test_successful_tool_not_failed() -> None:
    reg = ToolRegistry([add])
    result = await reg.run(_tool_call("add", {"a": 2, "b": 3}), _session())
    assert not result.failed
    assert result.content == "5"
    assert result.name == "add"


async def test_successful_tool_call_id_forwarded() -> None:
    reg = ToolRegistry([add])
    result = await reg.run(_tool_call("add", {"a": 1, "b": 1}, id="my-id"), _session())
    assert result.tool_call_id == "my-id"


# ---------------------------------------------------------------------------
# Raising tool
# ---------------------------------------------------------------------------


async def test_raising_tool_returns_failed_result() -> None:
    reg = ToolRegistry([always_raises])
    result = await reg.run(_tool_call("always_raises", {"msg": "boom"}), _session())
    assert result.failed
    assert "boom" in result.content


async def test_raising_tool_does_not_propagate() -> None:
    reg = ToolRegistry([always_raises])
    # Must not raise
    result = await reg.run(_tool_call("always_raises", {"msg": "x"}), _session())
    assert result.failed


# ---------------------------------------------------------------------------
# Timeout
# ---------------------------------------------------------------------------


async def test_timeout_returns_failed() -> None:
    reg = ToolRegistry([slow_tool], timeout=0.05)
    result = await reg.run(_tool_call("slow_tool", {"seconds": 10.0}), _session())
    assert result.failed


# ---------------------------------------------------------------------------
# Unknown tool name
# ---------------------------------------------------------------------------


async def test_unknown_tool_returns_failed() -> None:
    reg = ToolRegistry()
    result = await reg.run(_tool_call("no_such_tool", {}), _session())
    assert result.failed
    assert "no_such_tool" in result.content


# ---------------------------------------------------------------------------
# Built-in change_role
# ---------------------------------------------------------------------------


async def test_change_role_rewrites_session_role() -> None:
    reg = ToolRegistry()
    s = _session(role="guard")
    result = await reg.run(_tool_call("change_role", {"role": "merchant"}), s)
    assert not result.failed
    assert s.role == "merchant"


async def test_change_role_same_session_object() -> None:
    reg = ToolRegistry()
    s = _session(role="guard")
    original = s
    await reg.run(_tool_call("change_role", {"role": "merchant"}), s)
    assert s is original


async def test_change_role_without_instruction_leaves_instruction_unchanged() -> None:
    reg = ToolRegistry()
    s = _session(role="guard", instruction="original instruction")
    await reg.run(_tool_call("change_role", {"role": "merchant"}), s)
    assert s.instruction == "original instruction"


async def test_change_role_with_instruction_updates_it() -> None:
    reg = ToolRegistry()
    s = _session(role="guard", instruction="old")
    await reg.run(
        _tool_call("change_role", {"role": "merchant", "instruction": "new"}), s
    )
    assert s.instruction == "new"


# ---------------------------------------------------------------------------
# change_role is always present in the registry
# ---------------------------------------------------------------------------


def test_change_role_always_registered() -> None:
    reg = ToolRegistry()
    assert "change_role" in {t.name for t in reg.tools}


# ---------------------------------------------------------------------------
# Public API exports
# ---------------------------------------------------------------------------


def test_tool_registry_exported() -> None:
    assert hop.ToolRegistry is ToolRegistry


def test_tool_result_exported() -> None:
    assert hop.ToolResult is ToolResult


def test_tool_exported() -> None:
    assert hop.tool is tool
    assert hop.Tool is Tool


# ---------------------------------------------------------------------------
# Schema from type hints and docstring
# ---------------------------------------------------------------------------


class Mood(Enum):
    CALM = "calm"
    ANGRY = "angry"


def test_schema_from_type_hints() -> None:
    @tool
    def act(
        place: str,
        steps: int,
        speed: float = 1.0,
        loud: bool = False,
        tags: list[str] | None = None,
        style: Literal["walk", "run"] = "walk",
        mood: Mood = Mood.CALM,
    ) -> str:
        """Move somewhere.

        Longer explanation.
        """
        return ""

    assert act.name == "act"
    assert act.description == "Move somewhere.\n\nLonger explanation."
    schema = act.parameters
    assert schema["type"] == "object"
    assert schema["required"] == ["place", "steps"]
    props = schema["properties"]
    assert props["place"] == {"type": "string"}
    assert props["steps"] == {"type": "integer"}
    assert props["speed"] == {"type": "number", "default": 1.0}
    assert props["loud"] == {"type": "boolean", "default": False}
    assert props["tags"] == {"type": "array", "items": {"type": "string"}, "default": None}
    assert props["style"] == {"enum": ["walk", "run"], "default": "walk"}
    assert props["mood"] == {"enum": ["calm", "angry"]}


def test_tool_decorator_with_options() -> None:
    @tool(name="say", description="Speak.")
    def speak(text: str) -> str:
        return text

    assert speak.name == "say"
    assert speak.description == "Speak."
    assert speak("hi") == "hi"  # still callable directly


def test_no_argument_tool_schema() -> None:
    @tool
    async def sound_alarm() -> str:
        """Ring the bell."""
        return "ring"

    assert sound_alarm.parameters == {"type": "object", "properties": {}}
    assert sound_alarm.is_async


async def test_string_numbers_are_coerced() -> None:
    reg = ToolRegistry([add])
    result = await reg.run(_tool_call("add", {"a": "2", "b": 3.0}), _session())
    assert not result.failed
    assert result.content == "5"


async def test_missing_argument_is_a_failed_result() -> None:
    reg = ToolRegistry([add])
    result = await reg.run(_tool_call("add", {"a": 1}), _session())
    assert result.failed
    assert "TypeError" in result.content


async def test_unknown_argument_is_a_failed_result() -> None:
    reg = ToolRegistry([add])
    result = await reg.run(_tool_call("add", {"a": 1, "b": 2, "c": 3}), _session())
    assert result.failed


async def test_plain_function_is_wrapped() -> None:
    def shout(text: str) -> str:
        """Shout."""
        return text.upper()

    reg = ToolRegistry([shout])
    assert reg.get("shout").parameters["required"] == ["text"]
    result = await reg.run(_tool_call("shout", {"text": "hey"}), _session())
    assert result.content == "HEY"


async def test_run_accepts_a_mapping() -> None:
    reg = ToolRegistry([add])
    result = await reg.run({"name": "add", "args": {"a": 1, "b": 2}, "id": "x"}, _session())
    assert result.content == "3"
    assert result.tool_call_id == "x"
