"""Message: the first-party message entity that session history stores.

Also holds :class:`Prompt`, the input to one model call.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Literal, Sequence


# ---------------------------------------------------------------------------
# ToolCall — a single tool invocation request inside an agent message
# ---------------------------------------------------------------------------


@dataclass
class ToolCall:
    """One tool call requested by an agent.

    Attributes
    ----------
    name:
        The tool name.
    args:
        Keyword arguments to pass to the tool.
    id:
        The opaque call identifier the model assigned.  ``None`` when the
        model did not provide one.
    meta:
        Provider data that must travel back to the same provider on the
        next call (for example a Gemini ``thoughtSignature``).  Empty for
        most providers.  JSON-safe values only.
    """

    name: str
    args: dict[str, Any] = field(default_factory=dict)
    id: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"name": self.name, "args": self.args, "id": self.id}
        if self.meta:
            d["meta"] = self.meta
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ToolCall:
        return cls(
            name=d["name"],
            args=d.get("args", {}),
            id=d.get("id"),
            meta=d.get("meta", {}),
        )


# ---------------------------------------------------------------------------
# Author literal
# ---------------------------------------------------------------------------

Author = Literal["user", "agent", "tool"]
_VALID_AUTHORS: frozenset[str] = frozenset({"user", "agent", "tool"})


# ---------------------------------------------------------------------------
# Message
# ---------------------------------------------------------------------------


class Message:
    """A single message in a session's history.

    Every message records when it was created, who created it, and what
    they said.  Agent messages may also carry tool calls.  Tool messages
    record which call they answer and whether it failed.

    Parameters
    ----------
    author:
        ``"user"``, ``"agent"``, or ``"tool"``.
    content:
        The text content.
    tool_calls:
        Tool calls requested by an agent message.  Must be empty (or
        omitted) for ``"user"`` and ``"tool"`` messages; a non-empty
        value on those authors raises ``ValueError``.
    tool_call_id:
        The call id this tool message answers.  Meaningful only when
        ``author == "tool"``.
    failed:
        ``True`` when the tool raised, timed out, or was not found.
        Meaningful only when ``author == "tool"``.
    created_at:
        When the message was created.  Must be timezone-aware.  Defaults
        to the current UTC time when omitted.
    """

    def __init__(
        self,
        *,
        author: Author,
        content: str,
        tool_calls: list[ToolCall] | None = None,
        tool_call_id: str | None = None,
        failed: bool = False,
        created_at: datetime | None = None,
    ) -> None:
        if author not in _VALID_AUTHORS:
            raise ValueError(
                f"author must be one of {sorted(_VALID_AUTHORS)!r}, got {author!r}."
            )
        if tool_calls and author != "agent":
            raise ValueError(
                f"tool_calls may only be set on an agent message, not {author!r}."
            )
        self.author: Author = author
        self.content: str = content
        self.tool_calls: list[ToolCall] = tool_calls or []
        self.tool_call_id: str | None = tool_call_id
        self.failed: bool = failed
        self.created_at: datetime = (
            created_at if created_at is not None else datetime.now(UTC)
        )

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-safe plain dict."""
        return {
            "author": self.author,
            "content": self.content,
            "tool_calls": [tc.to_dict() for tc in self.tool_calls],
            "tool_call_id": self.tool_call_id,
            "failed": self.failed,
            "created_at": self.created_at.isoformat(),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Message:
        """Rebuild a ``Message`` from :meth:`to_dict`."""
        created_at_raw = d.get("created_at")
        created_at: datetime | None = None
        if created_at_raw:
            created_at = datetime.fromisoformat(created_at_raw)
            if created_at.tzinfo is None:
                # Treat naive timestamps from older serializations as UTC.
                created_at = created_at.replace(tzinfo=UTC)

        return cls(
            author=d["author"],
            content=d.get("content", ""),
            tool_calls=[ToolCall.from_dict(tc) for tc in d.get("tool_calls", [])],
            tool_call_id=d.get("tool_call_id"),
            failed=bool(d.get("failed", False)),
            created_at=created_at,
        )

    # ------------------------------------------------------------------
    # Dunder helpers
    # ------------------------------------------------------------------

    def __repr__(self) -> str:  # pragma: no cover
        ts = self.created_at.isoformat(timespec="seconds")
        preview = self.content[:60].replace("\n", " ")
        base = f"Message(author={self.author!r}, created_at={ts!r}, content={preview!r}"
        if self.tool_calls:
            names = [tc.name for tc in self.tool_calls]
            base += f", tool_calls={names!r}"
        if self.tool_call_id:
            base += f", tool_call_id={self.tool_call_id!r}"
        if self.failed:
            base += ", failed=True"
        return base + ")"

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Message):
            return NotImplemented
        return (
            self.author == other.author
            and self.content == other.content
            and self.tool_calls == other.tool_calls
            and self.tool_call_id == other.tool_call_id
            and self.failed == other.failed
            and self.created_at == other.created_at
        )


# ---------------------------------------------------------------------------
# Prompt — what one model call receives
# ---------------------------------------------------------------------------


@dataclass
class Prompt:
    """The input to one model call, as assembled by Hoppers.

    The stable prefix sections (agent instructions, session instruction,
    long-term memory slice, short memory) are kept in :attr:`system`,
    apart from the conversation.  Each provider adapter places them where
    that provider expects system text, so the prefix stays identical
    between turns and prefix caches hit.

    Attributes
    ----------
    system:
        System sections in prompt order.  Empty sections are left out.
    messages:
        The conversation: session history followed by the new input.
    """

    system: list[str] = field(default_factory=list)
    messages: list[Message] = field(default_factory=list)

    @classmethod
    def of(cls, value: Prompt | str | Sequence[Message]) -> Prompt:
        """Coerce a string, a list of messages, or a ``Prompt`` to a ``Prompt``.

        A string becomes one user message.
        """
        if isinstance(value, Prompt):
            return value
        if isinstance(value, str):
            return cls(messages=[Message(author="user", content=value)])
        return cls(messages=list(value))
