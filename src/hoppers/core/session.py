"""Session: the unit that moves through queues, carrying history and short memory."""

from __future__ import annotations

from typing import Any

from hoppers.core.message import Message


class Session:
    """The unit that sits in a queue.

    In a game, each NPC is a session.  In a research pipeline, each
    work item is a session.  Sessions move by value: the object itself
    is passed from place to place; no copy is made inside one process.

    A session is in exactly one place at a time (a queue, an agent, or
    the tool pillar).  :meth:`acquire` claims it; :meth:`release` frees
    it.  Trying to acquire a session that is already held raises
    :exc:`RuntimeError`.

    Parameters
    ----------
    id:
        Unique identifier for this session.
    role:
        The kind of agent currently responsible for this session.
    instruction:
        The per-session instruction (distinct from the agent's own role).
    priority:
        Starting priority.  Queues raise it over time via aging.
        Defaults to ``0``.
    """

    def __init__(
        self,
        id: str,
        *,
        role: str,
        instruction: str,
        priority: float = 0.0,
    ) -> None:
        self.id: str = id
        self.role: str = role
        self.instruction: str = instruction
        self.priority: float = priority

        self.history: list[Message] = []
        self.short_memory: str = ""
        #: Set by a session store: the stored version this object was loaded at.
        self.version: int = 0

        self._holder: str | None = None

    # ------------------------------------------------------------------
    # Holder (ownership) protocol
    # ------------------------------------------------------------------

    @property
    def holder(self) -> str | None:
        """Read-only view of the current holder name, or ``None``."""
        return self._holder

    def acquire(self, holder: str) -> None:
        """Claim this session for *holder*.

        Parameters
        ----------
        holder:
            A queue name, agent role name, or ``"tool"``.

        Raises
        ------
        RuntimeError
            If the session is already held by someone.
        """
        if self._holder is not None:
            raise RuntimeError(
                f"Session {self.id!r} is already held by {self._holder!r}; "
                f"cannot acquire for {holder!r}."
            )
        self._holder = holder

    def release(self) -> None:
        """Release this session so the next place can acquire it."""
        self._holder = None

    # ------------------------------------------------------------------
    # Role change
    # ------------------------------------------------------------------

    def change_role(self, new_role: str) -> None:
        """Rewrite the session's role.

        This is the *only* way to change a session's role.  Enforcement
        of *who* may call this belongs in the runtime step, not here.

        Parameters
        ----------
        new_role:
            The name of the new agent role.
        """
        self.role = new_role

    # ------------------------------------------------------------------
    # Wire format (networked queues)
    # ------------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        """Serialize the fields a queue carries across a process boundary."""
        return {
            "id": self.id,
            "role": self.role,
            "instruction": self.instruction,
            "priority": self.priority,
            "short_memory": self.short_memory,
            "history": [m.to_dict() for m in self.history],
            "holder": self._holder,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Session:
        """Rebuild a session from :meth:`to_dict`.

        The holder is restored as-is so the receiving queue can
        ``release`` it and hand it to the consumer.
        """
        session = cls(
            data["id"],
            role=data["role"],
            instruction=data["instruction"],
            priority=float(data.get("priority", 0.0)),
        )
        session.short_memory = data.get("short_memory", "")
        session.history = [Message.from_dict(m) for m in data.get("history", [])]
        session._holder = data.get("holder")
        return session

    def replace_state(self, other: Session) -> None:
        """Copy the traveling fields from *other* onto this session.

        ``id`` and the holder stay as they are. A queue uses this when
        the serialized copy belongs to a session object this process
        already holds.
        """
        self.role = other.role
        self.instruction = other.instruction
        self.priority = other.priority
        self.short_memory = other.short_memory
        self.history = list(other.history)  # shallow copy of Message objects

    # ------------------------------------------------------------------
    # Dunder helpers
    # ------------------------------------------------------------------

    def __repr__(self) -> str:  # pragma: no cover
        return (
            f"Session(id={self.id!r}, role={self.role!r}, "
            f"holder={self._holder!r}, priority={self.priority})"
        )
