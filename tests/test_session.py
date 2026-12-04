"""Tests for hoppers.Session."""

import pytest

import hoppers as hop
from hoppers.core.session import Session


# ---------------------------------------------------------------------------
# Construction defaults
# ---------------------------------------------------------------------------


def test_fresh_session_history_empty() -> None:
    s = Session("s1", role="guard", instruction="Watch the gate.")
    assert s.history == []


def test_fresh_session_short_memory_empty() -> None:
    s = Session("s1", role="guard", instruction="Watch the gate.")
    assert s.short_memory == ""


def test_fresh_session_id_role_instruction() -> None:
    s = Session("npc-17", role="guard", instruction="Keeps watch at the north gate.")
    assert s.id == "npc-17"
    assert s.role == "guard"
    assert s.instruction == "Keeps watch at the north gate."


def test_fresh_session_holder_is_none() -> None:
    s = Session("s1", role="guard", instruction=".")
    assert s.holder is None


def test_default_priority_zero() -> None:
    s = Session("s1", role="guard", instruction=".")
    assert s.priority == 0.0


def test_custom_priority() -> None:
    s = Session("s1", role="guard", instruction=".", priority=5.0)
    assert s.priority == 5.0


# ---------------------------------------------------------------------------
# Holder transitions
# ---------------------------------------------------------------------------


def test_acquire_sets_holder() -> None:
    s = Session("s1", role="guard", instruction=".")
    s.acquire("queue-a")
    assert s.holder == "queue-a"


def test_release_clears_holder() -> None:
    s = Session("s1", role="guard", instruction=".")
    s.acquire("queue-a")
    s.release()
    assert s.holder is None


def test_acquire_after_release_succeeds() -> None:
    s = Session("s1", role="guard", instruction=".")
    s.acquire("queue-a")
    s.release()
    s.acquire("agent-guard")
    assert s.holder == "agent-guard"


def test_holder_transition_none_to_queue_to_agent() -> None:
    s = Session("s1", role="guard", instruction=".")
    assert s.holder is None
    s.acquire("queue-npc")
    assert s.holder == "queue-npc"
    s.release()
    s.acquire("agent-guard")
    assert s.holder == "agent-guard"


def test_holder_tool_string() -> None:
    s = Session("s1", role="guard", instruction=".")
    s.acquire("tool")
    assert s.holder == "tool"


# ---------------------------------------------------------------------------
# Double-acquire raises
# ---------------------------------------------------------------------------


def test_double_acquire_raises_runtime_error() -> None:
    s = Session("s1", role="guard", instruction=".")
    s.acquire("queue-a")
    with pytest.raises(RuntimeError, match="already held"):
        s.acquire("queue-b")


def test_double_acquire_error_mentions_current_holder() -> None:
    s = Session("s1", role="guard", instruction=".")
    s.acquire("queue-a")
    with pytest.raises(RuntimeError, match="queue-a"):
        s.acquire("agent-guard")


# ---------------------------------------------------------------------------
# change_role
# ---------------------------------------------------------------------------


def test_change_role_rewrites_role() -> None:
    s = Session("s1", role="guard", instruction=".")
    s.change_role("merchant")
    assert s.role == "merchant"


def test_change_role_same_object() -> None:
    s = Session("s1", role="guard", instruction=".")
    original = s
    s.change_role("merchant")
    assert s is original


def test_change_role_does_not_clear_holder() -> None:
    s = Session("s1", role="guard", instruction=".")
    s.acquire("queue-a")
    s.change_role("merchant")
    assert s.holder == "queue-a"


# ---------------------------------------------------------------------------
# Public API exports
# ---------------------------------------------------------------------------


def test_session_exported_from_hoppers() -> None:
    assert hop.Session is Session


# ---------------------------------------------------------------------------
# Wire format
# ---------------------------------------------------------------------------


def test_session_to_dict_roundtrip_keeps_history_and_holder() -> None:
    from hoppers.core.message import Message, ToolCall

    s = Session("npc", role="guard", instruction="watch", priority=3)
    s.short_memory = "older turns"
    s.history.append(Message(author="user", content="hi"))
    s.history.append(
        Message(
            author="agent",
            content="",
            tool_calls=[ToolCall(name="speak", args={"text": "halt"}, id="tc1")],
        )
    )
    s.acquire("agent:guard")

    copy = Session.from_dict(s.to_dict())
    assert copy is not s
    assert copy.id == "npc"
    assert copy.role == "guard"
    assert copy.instruction == "watch"
    assert copy.priority == 3
    assert copy.short_memory == "older turns"
    assert copy.holder == "agent:guard"
    assert copy.history[0].content == "hi"
    assert copy.history[0].author == "user"
    assert copy.history[1].tool_calls[0].name == "speak"
    assert copy.history[1].tool_calls[0].args == {"text": "halt"}


def test_replace_state_keeps_identity_and_holder() -> None:
    s = Session("npc", role="guard", instruction="old", priority=1)
    s.acquire("q")
    other = Session.from_dict(s.to_dict())
    other.role = "merchant"
    other.instruction = "new"
    other.priority = 4
    other.short_memory = "sum"
    s.replace_state(other)
    assert s is not other
    assert s.holder == "q"
    assert s.role == "merchant"
    assert s.instruction == "new"
    assert s.priority == 4
    assert s.short_memory == "sum"
