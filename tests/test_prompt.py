"""Tests for hoppers.core.prompt: assemble, FullHistory, Compacting."""

from dataclasses import dataclass

import hoppers as hop
from hoppers.core.agent import Agent
from hoppers.core.message import Message, Prompt
from hoppers.core.prompt import Compacting, FullHistory, MemoryPolicy, assemble
from hoppers.core.session import Session
from hoppers.llm import connect_llm


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _agent(instructions: str = "You are a guard.") -> Agent:
    llm = connect_llm("openai", model="gpt-4o", api_key="sk-fake")
    return Agent(instructions, llm=llm)


def _session(
    role: str = "guard",
    instruction: str = "Watch the gate.",
    short_memory: str = "",
) -> Session:
    s = Session("s1", role=role, instruction=instruction)
    s.short_memory = short_memory
    return s


@dataclass
class _Part:
    """One prompt part in order: a system section or a conversation message."""

    kind: str  # "system", "user", "agent", "tool"
    content: str


def _flat(prompt: Prompt) -> list[_Part]:
    assert isinstance(prompt, Prompt)
    parts = [_Part("system", s) for s in prompt.system]
    parts.extend(_Part(m.author, m.content) for m in prompt.messages)
    return parts


def _trivial_summarizer(prev: str, msgs: list) -> str:
    return f"[summary of {len(msgs)} messages; prev={prev!r}]"


# ---------------------------------------------------------------------------
# All six parts present and in order
# ---------------------------------------------------------------------------


def test_all_six_parts_in_order() -> None:
    agent = _agent("Agent instructions.")
    session = _session(instruction="Session instruction.", short_memory="Short memory.")
    # Put a couple of messages in history
    session.history.append(Message(author="user", content="hi"))
    session.history.append(Message(author="agent", content="hello"))

    msgs = _flat(assemble(agent, session, "new input", long_term_slice="memory slice"))

    contents = [m.content for m in msgs]
    assert contents[0] == "Agent instructions."
    assert contents[1] == "Session instruction."
    assert "Short memory." in contents[2]
    assert contents[3] == "hi"
    assert contents[4] == "hello"
    # The memory slice changes every turn, so it rides on the new input,
    # after the history, where it cannot break the cached prefix.
    assert contents[5] == "Relevant memory:\nmemory slice\n\nnew input"


def test_all_six_parts_correct_types() -> None:
    agent = _agent("Agent instructions.")
    session = _session(instruction="Session instruction.", short_memory="Short memory.")
    session.history.append(Message(author="user", content="hi"))
    session.history.append(Message(author="agent", content="hello"))

    msgs = _flat(assemble(agent, session, "new input", long_term_slice="mem"))

    kinds = [m.kind for m in msgs]
    # agent, session, short memory, history user, history agent, memory + new input
    assert kinds == ["system", "system", "system", "user", "agent", "user"]


# ---------------------------------------------------------------------------
# Omission of empty sections
# ---------------------------------------------------------------------------


def test_no_long_term_slice_omitted() -> None:
    agent = _agent("Agent instructions.")
    session = _session(instruction="Session instruction.")
    msgs = _flat(assemble(agent, session, "hi"))
    contents = [m.content for m in msgs]
    assert not any("Relevant memory:" in c for c in contents)


def test_no_short_memory_omitted() -> None:
    agent = _agent("Agent instructions.")
    session = _session(instruction="Session instruction.", short_memory="")
    msgs = _flat(assemble(agent, session, "hi"))
    contents = [m.content for m in msgs]
    assert not any("Summary of earlier conversation:" in c for c in contents)


def test_no_history_omitted() -> None:
    agent = _agent("Agent instructions.")
    session = _session()
    msgs = _flat(assemble(agent, session, "hi"))
    # Only agent instructions, session instruction, new input
    assert len(msgs) == 3


def test_empty_new_input_omitted() -> None:
    agent = _agent("instructions")
    session = _session(instruction="instr")
    msgs = _flat(assemble(agent, session, ""))
    # agent + session instruction only
    assert len(msgs) == 2
    assert not any(m.kind == "user" for m in msgs)


def test_agent_instructions_always_first_when_present() -> None:
    agent = _agent("My instructions.")
    session = _session()
    msgs = _flat(assemble(agent, session, "hi"))
    assert msgs[0].kind == "system"
    assert msgs[0].content == "My instructions."


# ---------------------------------------------------------------------------
# Stable prefix across turns
# ---------------------------------------------------------------------------


def test_stable_prefix_across_turns() -> None:
    """The turn-1 prompt (without the new input) is a prefix of turn-2."""
    agent = _agent("Agent instructions.")
    session = _session(instruction="Session instruction.")

    # Turn 1
    msgs_t1 = _flat(assemble(agent, session, "first question", long_term_slice="mem"))

    # Simulate the runtime appending the turn to history
    session.history.append(Message(author="user", content="first question"))
    session.history.append(Message(author="agent", content="first answer"))

    # Turn 2
    msgs_t2 = _flat(assemble(agent, session, "second question", long_term_slice="mem"))

    # Everything in turn-1 before its user message (which carried the memory
    # slice) must appear as the same prefix in turn-2.
    for i, msg in enumerate(msgs_t1[:-1]):
        assert msgs_t2[i].content == msg.content, (
            f"Prefix diverged at index {i}: {msgs_t2[i].content!r} != {msg.content!r}"
        )


# ---------------------------------------------------------------------------
# assemble is pure — does not mutate session.history
# ---------------------------------------------------------------------------


def test_assemble_does_not_mutate_history() -> None:
    agent = _agent()
    session = _session()
    session.history.append(Message(author="user", content="hi"))
    before = len(session.history)
    assemble(agent, session, "new")
    assert len(session.history) == before


# ---------------------------------------------------------------------------
# FullHistory policy
# ---------------------------------------------------------------------------


def test_full_history_compact_returns_none() -> None:
    policy = FullHistory()
    session = _session()
    for _ in range(20):
        session.history.append(Message(author="user", content="x"))
    result = policy.compact(session)
    assert result is None


def test_full_history_does_not_change_history() -> None:
    policy = FullHistory()
    session = _session()
    for _ in range(10):
        session.history.append(Message(author="user", content="x"))
    before = list(session.history)
    policy.compact(session)
    assert session.history == before


# ---------------------------------------------------------------------------
# Compacting policy
# ---------------------------------------------------------------------------


def test_compacting_below_threshold_no_compact() -> None:
    policy = Compacting(threshold=4, summarizer=_trivial_summarizer)
    session = _session()
    for _ in range(4):
        session.history.append(Message(author="user", content="x"))
    result = policy.compact(session)
    assert result is None
    assert session.short_memory == ""


def test_compacting_above_threshold_returns_summary() -> None:
    policy = Compacting(threshold=4, summarizer=_trivial_summarizer, keep_recent=2)
    session = _session()
    for i in range(5):
        session.history.append(Message(author="user", content=f"msg-{i}"))
    result = policy.compact(session)
    assert result is not None
    assert "summary" in result.lower()


def test_compacting_sets_short_memory() -> None:
    policy = Compacting(threshold=4, summarizer=_trivial_summarizer, keep_recent=2)
    session = _session()
    for i in range(5):
        session.history.append(Message(author="user", content=f"msg-{i}"))
    policy.compact(session)
    assert session.short_memory != ""


def test_compacting_keeps_recent_messages() -> None:
    policy = Compacting(threshold=4, summarizer=_trivial_summarizer, keep_recent=2)
    session = _session()
    msgs = [Message(author="user", content=f"msg-{i}") for i in range(5)]
    session.history = list(msgs)
    policy.compact(session)
    assert len(session.history) == 2
    assert session.history[0].content == "msg-3"
    assert session.history[1].content == "msg-4"


def test_compacting_summarizer_called_once_not_sliding_window() -> None:
    call_count = 0

    def counting_summarizer(prev: str, msgs: list) -> str:
        nonlocal call_count
        call_count += 1
        return "summary"

    policy = Compacting(threshold=4, summarizer=counting_summarizer, keep_recent=2)
    session = _session()

    # 5 messages — triggers compaction once
    for i in range(5):
        session.history.append(Message(author="user", content=f"msg-{i}"))
    policy.compact(session)
    assert call_count == 1

    # After compaction, history has 2 messages (< threshold=4); no more compaction
    session.history.append(Message(author="user", content="msg-5"))
    session.history.append(Message(author="user", content="msg-6"))
    policy.compact(session)
    assert call_count == 1, "summarizer should not be called again when below threshold"


def test_compacting_passes_previous_short_memory_to_summarizer() -> None:
    received: list[str] = []

    def capturing_summarizer(prev: str, msgs: list) -> str:
        received.append(prev)
        return "new summary"

    policy = Compacting(threshold=4, summarizer=capturing_summarizer, keep_recent=2)
    session = _session(short_memory="existing summary")
    for i in range(5):
        session.history.append(Message(author="user", content=f"msg-{i}"))
    policy.compact(session)
    assert received[0] == "existing summary"


# ---------------------------------------------------------------------------
# Public API exports
# ---------------------------------------------------------------------------


def test_full_history_exported() -> None:
    assert hop.FullHistory is FullHistory


def test_compacting_exported() -> None:
    assert hop.Compacting is Compacting


def test_memory_policy_exported() -> None:
    assert hop.MemoryPolicy is MemoryPolicy


def test_full_history_satisfies_memory_policy_protocol() -> None:
    assert isinstance(FullHistory(), MemoryPolicy)


def test_compacting_satisfies_memory_policy_protocol() -> None:
    policy = Compacting(threshold=4, summarizer=_trivial_summarizer)
    assert isinstance(policy, MemoryPolicy)


def test_assemble_keeps_system_sections_apart() -> None:
    agent = _agent("Agent instructions.")
    session = _session(instruction="Session instruction.")
    session.history.append(Message(author="user", content="hi"))
    prompt = assemble(agent, session, "new")
    assert prompt.system == ["Agent instructions.", "Session instruction."]
    assert [m.content for m in prompt.messages] == ["hi", "new"]
    assert prompt.messages[0] is session.history[0]


# ---------------------------------------------------------------------------
# Long-term memory placement (prefix caching)
# ---------------------------------------------------------------------------


def test_changing_memory_slice_keeps_history_prefix() -> None:
    """A different memory slice must not change anything before the new input."""
    agent = _agent("Agent instructions.")
    session = _session(instruction="Session instruction.")
    session.history.append(Message(author="user", content="old question"))
    session.history.append(Message(author="agent", content="old answer"))

    a = assemble(agent, session, "next", long_term_slice="slice A")
    b = assemble(agent, session, "next", long_term_slice="slice B")

    assert a.system == b.system
    assert [m.content for m in a.messages[:-1]] == [m.content for m in b.messages[:-1]]
    assert a.messages[-1].content != b.messages[-1].content


def test_memory_stays_on_turn_message_for_later_steps() -> None:
    """Step 2 of a turn sees the slice on the same message, so step 1 is its prefix."""
    agent = _agent("Agent instructions.")
    session = _session(instruction="Session instruction.")
    session.history.append(Message(author="user", content="earlier"))
    turn_start = len(session.history)

    step1 = assemble(agent, session, "question", long_term_slice="mem")

    # The runtime stores the plain input, then the agent's tool call and result.
    session.history.append(Message(author="user", content="question"))
    session.history.append(Message(author="agent", content="calling a tool"))
    session.history.append(Message(author="tool", content="result"))

    step2 = assemble(agent, session, "", long_term_slice="mem", turn_start=turn_start)

    assert step1.system == step2.system
    for i, msg in enumerate(step1.messages):
        assert step2.messages[i].content == msg.content
    # History itself is untouched.
    assert session.history[turn_start].content == "question"


def test_memory_without_a_user_message_falls_back_to_system() -> None:
    agent = _agent("Agent instructions.")
    session = _session(instruction="Session instruction.")
    prompt = assemble(agent, session, "", long_term_slice="mem")
    assert prompt.system[-1] == "Relevant memory:\nmem"
