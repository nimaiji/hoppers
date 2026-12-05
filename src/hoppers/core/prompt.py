"""Prompt layout: assembles prompts in cache-friendly order and manages compaction."""

from __future__ import annotations

import inspect
import json
import logging
from typing import TYPE_CHECKING, Any, Awaitable, Callable, Protocol, runtime_checkable

from hoppers.core.message import Message, Prompt

if TYPE_CHECKING:
    from hoppers.core.agent import Agent
    from hoppers.core.session import Session
    from hoppers.llm import ChatModel

log = logging.getLogger("hoppers.memory")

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

    def compact(self, session: Session) -> str | None | Awaitable[str | None]:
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
        summarizer: Callable[[str, list[Message]], str | Awaitable[str]],
        keep_recent: int = 2,
    ) -> None:
        self._threshold = threshold
        self._summarizer = summarizer
        self._keep_recent = keep_recent

    def compact(self, session: Session) -> str | None | Awaitable[str | None]:
        if len(session.history) <= self._threshold:
            return None

        # Split: fold the old messages, keep the recent tail.
        split = len(session.history) - self._keep_recent
        to_fold = session.history[:split]
        keep = session.history[split:]

        summary = self._summarizer(session.short_memory, to_fold)
        if inspect.isawaitable(summary):
            return self._finish(session, summary, split)
        session.short_memory = summary
        session.history = keep

        return summary

    async def _finish(self, session: Session, pending: Awaitable[str], split: int) -> str | None:
        try:
            summary = await pending
        except Exception:
            log.warning("summarizer failed; history left as is", exc_info=True)
            return None
        # The history may have grown while the summary was written; keep the rest.
        session.short_memory = summary
        session.history = session.history[split:]
        return summary


def estimate_tokens(message: Message) -> int:
    """A cheap token estimate for one message: about four characters a token."""
    chars = len(message.content)
    for call in message.tool_calls:
        chars += len(call.name) + len(json.dumps(call.args, default=str))
    return chars // 4 + 4


class TokenBudget:
    """Keep a session's context under a token budget.

    After each turn the history is measured.  When it (plus the short
    memory) goes over *max_tokens*, two steps run, cheapest first:

    1. **Clip** old tool results: any tool message outside the recent tail
       longer than *clip_chars* is cut to that length.  No model call.
    2. **Fold** the oldest messages into ``session.short_memory`` with
       *summarizer*, keeping a recent tail of about *keep_recent_tokens*
       tokens.  A tool call is never separated from its result.

    Both steps rewrite the start of the history, which invalidates a prefix
    cache once.  Folding drops the history far below the budget, so it does
    not repeat every turn.  If the summarizer raises, the history is left
    untouched and the next turn tries again.

    Parameters
    ----------
    max_tokens:
        Budget for history plus short memory.
    summarizer:
        ``(previous_short_memory, messages_to_fold) -> str``, plain or
        ``async``.  :class:`LLMSummarizer` is one that calls a model.
    keep_recent_tokens:
        Size of the tail left in history after folding.  Defaults to a
        quarter of *max_tokens*.
    clip_chars:
        Length old tool results are cut to.  ``None`` turns clipping off.
    count:
        ``Message -> int`` token counter.  Defaults to :func:`estimate_tokens`.
    """

    def __init__(
        self,
        max_tokens: int,
        summarizer: Callable[[str, list[Message]], str | Awaitable[str]],
        *,
        keep_recent_tokens: int | None = None,
        clip_chars: int | None = 2000,
        count: Callable[[Message], int] = estimate_tokens,
    ) -> None:
        if max_tokens < 1:
            raise ValueError("max_tokens must be >= 1.")
        self.max_tokens = max_tokens
        self._summarizer = summarizer
        self._keep = keep_recent_tokens if keep_recent_tokens is not None else max(1, max_tokens // 4)
        self._clip = clip_chars
        self._count = count

    def _total(self, session: Session) -> int:
        n = sum(self._count(m) for m in session.history)
        if session.short_memory:
            n += len(session.short_memory) // 4 + 4
        return n

    def _tail_start(self, session: Session) -> int:
        """Index where the kept tail starts; never on a tool result."""
        history = session.history
        used = 0
        i = len(history)
        while i > 0:
            used += self._count(history[i - 1])
            if used > self._keep and i < len(history):
                break
            i -= 1
        while 0 < i < len(history) and history[i].author == "tool":
            i -= 1  # pull the agent message that made the call into the tail
        return i

    def compact(self, session: Session) -> str | None | Awaitable[str | None]:
        if self._total(session) <= self.max_tokens:
            return None
        split = self._tail_start(session)
        if self._clip is not None:
            for i, m in enumerate(session.history[:split]):
                if m.author == "tool" and len(m.content) > self._clip:
                    cut = len(m.content) - self._clip
                    session.history[i] = Message(
                        author="tool",
                        content=f"{m.content[: self._clip]}\n[clipped {cut} characters]",
                        tool_call_id=m.tool_call_id,
                        failed=m.failed,
                        created_at=m.created_at,
                    )
            if self._total(session) <= self.max_tokens:
                return None
        if split <= 0:
            return None
        pending = self._summarizer(session.short_memory, session.history[:split])
        if inspect.isawaitable(pending):
            return self._finish(session, pending, split)
        session.short_memory = pending
        session.history = session.history[split:]
        return pending

    async def _finish(self, session: Session, pending: Awaitable[str], split: int) -> str | None:
        try:
            summary = await pending
        except Exception:
            log.warning("summarizer failed; history left as is", exc_info=True)
            return None
        session.short_memory = summary
        session.history = session.history[split:]
        return summary


_SUMMARY_SYSTEM = (
    "You maintain the running memory of a conversation. Merge the previous "
    "summary and the new messages into one updated summary. Keep facts, "
    "decisions, names, numbers, open tasks and anything the agent promised. "
    "Drop pleasantries and repetition. Reply with the summary only."
)


class LLMSummarizer:
    """A summarizer that asks a model. Pass it to :class:`TokenBudget` or :class:`Compacting`.

    Parameters
    ----------
    llm:
        A :class:`~hoppers.llm.ChatModel`, usually a cheap one.
    instruction:
        System prompt for the summary call.
    max_chars:
        Each message is cut to this length in the transcript sent to the model.
    """

    def __init__(self, llm: ChatModel, *, instruction: str = _SUMMARY_SYSTEM, max_chars: int = 4000) -> None:
        self.llm = llm
        self.instruction = instruction
        self.max_chars = max_chars

    async def __call__(self, previous: str, messages: list[Message]) -> str:
        lines = []
        for m in messages:
            text = m.content[: self.max_chars]
            for call in m.tool_calls:
                text += f" [called {call.name}({json.dumps(call.args, default=str)[:200]})]"
            lines.append(f"{m.author}: {text}")
        body = (f"Previous summary:\n{previous}\n\n" if previous else "") + "New messages:\n" + "\n".join(lines)
        reply = await self.llm.complete(
            Prompt(system=[self.instruction], messages=[Message(author="user", content=body)])
        )
        return reply.content.strip()
