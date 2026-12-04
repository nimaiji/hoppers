"""Prompt layout: assembles prompts in cache-friendly order and manages compaction."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable, Protocol, runtime_checkable

from hoppers.core.message import Message, Prompt

if TYPE_CHECKING:
    from hoppers.core.agent import Agent
    from hoppers.core.session import Session

# Labels that prefix the injected system-message sections so the model can
# tell them apart.
_LONG_TERM_LABEL = "Relevant memory:"
_SHORT_MEMORY_LABEL = "Summary of earlier conversation:"


# ---------------------------------------------------------------------------
# Prompt assembly
# ---------------------------------------------------------------------------


def assemble(
    agent: Agent,
    session: Session,
    new_input: str,
    long_term_slice: str = "",
    turn_start: int | None = None,
) -> Prompt:
    """Build the prompt for one inference call.

    Messages are ordered to maximise KV-cache reuse: the parts that stay
    the same from turn to turn come first, and the parts that change come
    last.  The long-term memory slice is retrieved fresh for every turn, so
    it rides on the current turn's user message instead of sitting before
    the history; a new slice then leaves every earlier message cached.

    Sections are omitted when empty.  ``assemble`` is **pure**: it never
    mutates the session or its history.

    Order
    -----
    1. system: agent instructions
    2. system: session instruction
    3. system: session short memory / compacted summary (labelled)
    4. ``*session.history``: the message history
    5. user message: the new input, prefixed with the labelled long-term
       memory slice when there is one

    Sections 1-3 go in :attr:`Prompt.system`; 4-5 in :attr:`Prompt.messages`.
    Each provider adapter places the system sections where that provider
    expects them.

    Parameters
    ----------
    agent:
        The agent handling this session.
    session:
        The session being handled.
    new_input:
        The new user input text.  ``""`` on later steps of a turn, when the
        input is already in history.
    long_term_slice:
        A string retrieved from long-term memory for this turn, as returned
        by ``Memory.read``.  Pass ``""`` (the default) when long-term memory
        is not used.
    turn_start:
        Index in ``session.history`` of the current turn's user message.
        Used on later steps of a turn (``new_input == ""``) so the memory
        slice stays on that same message and the prompt of one step is a
        prefix of the next.  Without it, the slice falls back to a system
        section.
    """
    system: list[str] = []

    # 1 — agent instructions
    if agent.instructions:
        system.append(agent.instructions)

    # 2 — session instruction
    if session.instruction:
        system.append(session.instruction)

    # 3 — short memory (compacted summary)
    if session.short_memory:
        system.append(f"{_SHORT_MEMORY_LABEL}\n{session.short_memory}")

    # 4 — message history (a copy; assemble never mutates the session)
    messages: list[Message] = list(session.history)

    # 5 — new input, carrying the long-term memory slice
    memory = f"{_LONG_TERM_LABEL}\n{long_term_slice}" if long_term_slice else ""
    if new_input:
        content = f"{memory}\n\n{new_input}" if memory else new_input
        messages.append(Message(author="user", content=content))
    elif memory:
        if (
            turn_start is not None
            and 0 <= turn_start < len(messages)
            and messages[turn_start].author == "user"
        ):
            original = messages[turn_start]
            messages[turn_start] = Message(
                author="user",
                content=f"{memory}\n\n{original.content}",
                created_at=original.created_at,
            )
        else:
            system.append(memory)

    return Prompt(system=system, messages=messages)


# ---------------------------------------------------------------------------
# Memory policies
# ---------------------------------------------------------------------------


@runtime_checkable
class MemoryPolicy(Protocol):
    """Protocol for session compaction policies.

    ``compact`` is called after each turn.  It may mutate the session's
    ``history`` and ``short_memory`` in place and returns the text that
    should be stored in long-term memory, or ``None`` when no compaction
    happened.
    """

    def compact(self, session: Session) -> str | None:
        """Possibly compact *session* and return text for long-term memory.

        Returns
        -------
        str | None
            The summary text to store in long-term memory, or ``None`` if
            no compaction occurred this call.
        """
        ...


class FullHistory:
    """Never compacts.  History grows unbounded.

    Use as the default policy until baselines have been run.
    """

    def compact(self, session: Session) -> str | None:  # noqa: ARG002
        return None


class Compacting:
    """Compact history once when it passes a threshold.

    When ``len(session.history) > threshold``, the oldest
    ``len(history) - keep_recent`` messages are folded into a summary by
    calling *summarizer*.  The result is written to ``session.short_memory``
    and the folded messages are removed from ``session.history``.

    Because compaction drops the history well below the threshold, the next
    several turns will *not* trigger another compaction — this is the
    "fold once, not a sliding window" guarantee.

    *summarizer* is never called when the history is at or below the
    threshold, so the first several turns are free.

    Parameters
    ----------
    threshold:
        Compact when ``len(session.history) > threshold``.
    summarizer:
        ``(previous_short_memory: str, messages_to_fold: list[Message]) -> str``
        Called once per compaction.  Receives the current short memory so an
        incremental summary can incorporate it.
    keep_recent:
        How many of the most-recent messages to leave in history after
        compaction.  Defaults to ``2``.
    """

    def __init__(
        self,
        threshold: int,
        summarizer: Callable[[str, list[Message]], str],
        keep_recent: int = 2,
    ) -> None:
        self._threshold = threshold
        self._summarizer = summarizer
        self._keep_recent = keep_recent

    def compact(self, session: Session) -> str | None:
        if len(session.history) <= self._threshold:
            return None

        # Split: fold the old messages, keep the recent tail.
        split = len(session.history) - self._keep_recent
        to_fold = session.history[:split]
        keep = session.history[split:]

        summary = self._summarizer(session.short_memory, to_fold)
        session.short_memory = summary
        session.history = keep

        return summary
