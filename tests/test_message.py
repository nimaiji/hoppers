"""Tests for hoppers.core.message — Message and ToolCall."""

from __future__ import annotations

from datetime import UTC, datetime, timezone, timedelta

import pytest

from hoppers.core.message import Message, ToolCall


# ---------------------------------------------------------------------------
# ToolCall
# ---------------------------------------------------------------------------


def test_tool_call_basic() -> None:
    tc = ToolCall(name="speak", args={"text": "halt"}, id="tc1")
    assert tc.name == "speak"
    assert tc.args == {"text": "halt"}
    assert tc.id == "tc1"


def test_tool_call_roundtrip() -> None:
    tc = ToolCall(name="move", args={"to": "north"}, id="xyz")
    copy = ToolCall.from_dict(tc.to_dict())
    assert copy.name == tc.name
    assert copy.args == tc.args
    assert copy.id == tc.id


def test_tool_call_no_id() -> None:
    tc = ToolCall(name="look", args={})
    d = tc.to_dict()
    assert d["id"] is None
    copy = ToolCall.from_dict(d)
    assert copy.id is None


# ---------------------------------------------------------------------------
# Message construction
# ---------------------------------------------------------------------------


def test_user_message_created() -> None:
    m = Message(author="user", content="A stranger approaches")
    assert m.author == "user"
    assert m.content == "A stranger approaches"
    assert m.tool_calls == []
    assert m.tool_call_id is None
    assert m.failed is False


def test_agent_message_created() -> None:
    tc = ToolCall(name="speak", args={"text": "halt"}, id="tc1")
    m = Message(author="agent", content="", tool_calls=[tc])
    assert m.author == "agent"
    assert len(m.tool_calls) == 1
    assert m.tool_calls[0].name == "speak"


def test_tool_message_created() -> None:
    m = Message(author="tool", content="said halt", tool_call_id="tc1")
    assert m.author == "tool"
    assert m.content == "said halt"
    assert m.tool_call_id == "tc1"
    assert m.failed is False


def test_failed_tool_message() -> None:
    m = Message(author="tool", content="timeout", tool_call_id="tc1", failed=True)
    assert m.failed is True


def test_created_at_defaults_to_utc_now() -> None:
    before = datetime.now(UTC)
    m = Message(author="user", content="hi")
    after = datetime.now(UTC)
    assert m.created_at.tzinfo is not None
    assert before <= m.created_at <= after


def test_created_at_explicit() -> None:
    ts = datetime(2026, 1, 15, 10, 0, 0, tzinfo=UTC)
    m = Message(author="user", content="hi", created_at=ts)
    assert m.created_at == ts


def test_invalid_author_raises() -> None:
    with pytest.raises(ValueError, match="author"):
        Message(author="system", content="x")  # type: ignore[arg-type]


def test_tool_calls_on_user_raises() -> None:
    tc = ToolCall(name="speak", args={})
    with pytest.raises(ValueError, match="agent"):
        Message(author="user", content="x", tool_calls=[tc])


def test_tool_calls_on_tool_raises() -> None:
    tc = ToolCall(name="speak", args={})
    with pytest.raises(ValueError, match="agent"):
        Message(author="tool", content="x", tool_calls=[tc])


# ---------------------------------------------------------------------------
# Serialization round-trip
# ---------------------------------------------------------------------------


def test_user_message_roundtrip() -> None:
    ts = datetime(2026, 3, 1, 12, 0, 0, tzinfo=UTC)
    m = Message(author="user", content="hello", created_at=ts)
    copy = Message.from_dict(m.to_dict())
    assert copy.author == "user"
    assert copy.content == "hello"
    assert copy.created_at == ts
    assert copy.tool_calls == []
    assert copy.tool_call_id is None
    assert copy.failed is False


def test_agent_message_with_tool_calls_roundtrip() -> None:
    ts = datetime(2026, 3, 1, 12, 0, 0, tzinfo=UTC)
    tc = ToolCall(name="speak", args={"text": "halt"}, id="tc1")
    m = Message(author="agent", content="", tool_calls=[tc], created_at=ts)
    copy = Message.from_dict(m.to_dict())
    assert copy.author == "agent"
    assert copy.content == ""
    assert len(copy.tool_calls) == 1
    assert copy.tool_calls[0].name == "speak"
    assert copy.tool_calls[0].args == {"text": "halt"}
    assert copy.tool_calls[0].id == "tc1"
    assert copy.created_at == ts


def test_tool_message_roundtrip() -> None:
    ts = datetime(2026, 3, 1, 12, 0, 0, tzinfo=UTC)
    m = Message(
        author="tool",
        content="said halt",
        tool_call_id="tc1",
        failed=False,
        created_at=ts,
    )
    copy = Message.from_dict(m.to_dict())
    assert copy.author == "tool"
    assert copy.content == "said halt"
    assert copy.tool_call_id == "tc1"
    assert copy.failed is False
    assert copy.created_at == ts


def test_failed_tool_message_roundtrip() -> None:
    m = Message(author="tool", content="boom", tool_call_id="tc2", failed=True)
    copy = Message.from_dict(m.to_dict())
    assert copy.failed is True
    assert copy.tool_call_id == "tc2"


def test_naive_timestamp_treated_as_utc_on_deserialize() -> None:
    d = {
        "author": "user",
        "content": "hi",
        "tool_calls": [],
        "tool_call_id": None,
        "failed": False,
        "created_at": "2026-01-01T00:00:00",   # naive — no tz offset
    }
    m = Message.from_dict(d)
    assert m.created_at.tzinfo == UTC


# ---------------------------------------------------------------------------
# ToolCall meta and Prompt
# ---------------------------------------------------------------------------


def test_tool_call_meta_round_trip() -> None:
    tc = ToolCall(name="speak", args={"text": "halt"}, id="tc1", meta={"thought_signature": "abc"})
    m = Message(author="agent", content="", tool_calls=[tc])
    back = Message.from_dict(m.to_dict())
    assert back.tool_calls[0].meta == {"thought_signature": "abc"}
    assert back == m


def test_tool_call_without_meta_omits_it() -> None:
    assert "meta" not in ToolCall(name="x").to_dict()


def test_prompt_of_string_is_one_user_message() -> None:
    from hoppers.core.message import Prompt

    p = Prompt.of("hello")
    assert p.system == []
    assert len(p.messages) == 1
    assert p.messages[0].author == "user"
    assert p.messages[0].content == "hello"


def test_prompt_of_messages_and_prompt() -> None:
    from hoppers.core.message import Prompt

    msgs = [Message(author="user", content="a"), Message(author="agent", content="b")]
    p = Prompt.of(msgs)
    assert p.messages == msgs
    assert Prompt.of(p) is p


def test_message_equality() -> None:
    ts = datetime(2026, 1, 1, tzinfo=UTC)
    a = Message(author="user", content="hi", created_at=ts)
    b = Message(author="user", content="hi", created_at=ts)
    assert a == b


def test_message_inequality_different_author() -> None:
    ts = datetime(2026, 1, 1, tzinfo=UTC)
    a = Message(author="user", content="hi", created_at=ts)
    b = Message(author="agent", content="hi", created_at=ts)
    assert a != b
