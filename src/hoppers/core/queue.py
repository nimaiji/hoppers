"""Queue: in-process asyncio queue with aging-priority policy.

``memory`` is this module's :class:`Queue`. ``zmq`` lives in
:mod:`hoppers.core.zmq_queue` and is selected through :func:`connect_queue`
or :func:`open_queues`.
"""

from __future__ import annotations

import asyncio
import heapq
import itertools
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol, Sequence

if TYPE_CHECKING:
    from hoppers.core.session import Session


# ---------------------------------------------------------------------------
# Inspection types
# ---------------------------------------------------------------------------


def _make_queue_snapshot(sessions: list[dict[str, Any]]) -> dict[str, Any]:
    """Return a plain-dict snapshot of a queue's current contents."""
    return {"depth": len(sessions), "sessions": sessions}


@dataclass(order=True)
class _Entry:
    """Heap entry.  Sorted by (neg_priority, arrival_index) so the item
    with the *highest* effective priority leaves first; ties break on
    arrival order (smallest index first = FIFO).
    """

    # -(priority - age_rate * arrival_time).  With one age_rate per queue,
    # effective priority is priority + age_rate * (now - arrival_time), so
    # the order between two waiting entries never changes over time.  That
    # makes this a fixed heap key: pops are O(log n), not a full scan.
    neg_priority: float
    arrival_index: int           # ever-increasing counter
    arrival_time: float = field(compare=False)  # monotonic seconds
    session: Session = field(compare=False)


class Queue:
    """An in-process asyncio queue with aging-priority ordering.

    Sessions enter with :meth:`put` and leave with :meth:`get`.  While
    a session waits its effective priority grows linearly with time
    (``age_rate`` priority units per second), so no session waits
    forever.

    Parameters
    ----------
    name:
        A unique name for this queue.  Used as the holder string on
        sessions that are waiting here.
    feeds:
        The name of the agent role or tool pillar this queue supplies.
        Informational in version one; routing uses it in later steps.
    age_rate:
        How many priority units are added per second of waiting.
        Defaults to ``1.0``.
    """

    def __init__(self, name: str, feeds: str, age_rate: float = 1.0) -> None:
        self.name: str = name
        self.feeds: str = feeds
        self.age_rate: float = age_rate

        self._heap: list[_Entry] = []
        self._counter = itertools.count()   # arrival_index source
        self._event = asyncio.Event()       # woken whenever a session is added

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    async def put(self, session: Session) -> None:
        """Add *session* to the queue.

        Sets the session's holder to this queue's name.  The session
        must not already be held.

        Parameters
        ----------
        session:
            The :class:`~hoppers.core.session.Session` to enqueue.
        """
        session.acquire(self.name)
        now = time.monotonic()
        entry = _Entry(
            neg_priority=-(session.priority - self.age_rate * now),
            arrival_index=next(self._counter),
            arrival_time=now,
            session=session,
        )
        heapq.heappush(self._heap, entry)
        self._event.set()

    async def get(self, consumer: str) -> Session:
        """Wait for the highest-priority session and hand it to *consumer*.

        Effective priority at dequeue time is::

            base_priority + age_rate * seconds_waited

        Equal effective priority resolves by arrival order (FIFO).

        Parameters
        ----------
        consumer:
            The name that will own the session after this call (e.g. an
            agent role or ``"tool"``).

        Returns
        -------
        Session
            The session with the highest effective priority, with its
            holder already set to *consumer*.
        """
        session, _wait = await self.get_with_wait(consumer)
        return session

    async def get_with_wait(self, consumer: str) -> tuple[Session, float]:
        """Like :meth:`get`, but also return how long the session waited.

        Returns
        -------
        tuple[Session, float]
            The session and the seconds it spent in this queue
            (``put`` time to ``get`` time).
        """
        while True:
            got = self._pop(consumer)
            if got is not None:
                return got
            self._event.clear()
            await self._event.wait()

    async def try_get(self, consumer: str) -> tuple[Session, float] | None:
        """Hand off the next session, or return ``None`` if none is waiting.

        Does not block. Same holder transfer and aging rules as :meth:`get`.
        """
        return self._pop(consumer)

    async def aclose(self) -> None:
        """No resources to release. Networked queues override this."""
        return None

    def inspect(self) -> dict[str, Any]:
        """Return a snapshot of waiting sessions without blocking.

        The snapshot is a dict with:

        * ``depth`` – number of sessions currently in the queue.
        * ``sessions`` – list of dicts, each with ``session_id``,
          ``role``, ``priority``, ``age_seconds``, and
          ``effective_priority``, sorted by descending effective priority.
        """
        now = time.monotonic()
        sessions: list[dict[str, Any]] = []
        for entry in self._heap:
            age = now - entry.arrival_time
            ep = self._effective_priority(entry, now)
            sessions.append(
                {
                    "session_id": entry.session.id,
                    "role": entry.session.role,
                    "priority": entry.session.priority,
                    "age_seconds": round(age, 3),
                    "effective_priority": round(ep, 3),
                }
            )
        sessions.sort(key=lambda x: x["effective_priority"], reverse=True)
        return _make_queue_snapshot(sessions)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _pop(self, consumer: str) -> tuple[Session, float] | None:
        """Remove the best session, or return ``None`` when the heap is empty."""
        if not self._heap:
            return None
        now = time.monotonic()
        entry = heapq.heappop(self._heap)
        session = entry.session
        wait = now - entry.arrival_time
        session.release()
        session.acquire(consumer)
        if not self._heap:
            self._event.clear()
        return session, wait

    def _effective_priority(self, entry: _Entry, now: float) -> float:
        # Priority as captured at put (same rule as the zmq broker).
        return -entry.neg_priority + self.age_rate * now

    def __repr__(self) -> str:  # pragma: no cover
        return f"Queue(name={self.name!r}, feeds={self.feeds!r}, size={len(self._heap)})"


# Technologies App and connect_queue accept. Adding one means a new branch
# in open_queues plus a class with put / get / get_with_wait / aclose.
_QUEUE_KINDS: tuple[str, ...] = ("memory", "zmq")


class SessionQueue(Protocol):
    """What every queue backend has to implement.

    ``put`` claims the session for this queue. ``get`` waits and transfers
    the holder to *consumer*. ``get_with_wait`` also returns seconds spent
    waiting. ``try_get`` is the non-blocking form, used to fill a batch.
    Aging, when the backend has it, is applied at get time.
    """

    name: str
    feeds: str

    async def put(self, session: Session) -> None: ...

    async def get(self, consumer: str) -> Session: ...

    async def get_with_wait(self, consumer: str) -> tuple[Session, float]: ...

    async def try_get(self, consumer: str) -> tuple[Session, float] | None: ...

    async def aclose(self) -> None: ...

    def inspect(self) -> dict[str, Any]: ...


def open_queues(
    kind: str,
    specs: Sequence[tuple[str, str]],
    *,
    age_rate: float = 1.0,
    address: str | None = None,
) -> tuple[list[SessionQueue], Any]:
    """Open one backend and a queue for each ``(name, feeds)`` pair.

    Returns the queues, in the same order as *specs*, and the backend
    handle. The handle is ``None`` for ``memory`` and a
    :class:`~hoppers.core.zmq_queue.ZmqBroker` for ``zmq``. Every ``zmq``
    queue in the list shares that broker.

    Parameters
    ----------
    kind:
        ``"memory"`` or ``"zmq"``.
    address:
        Bind address for ``zmq``. Defaults to an ephemeral
        ``tcp://127.0.0.1`` port. Passing it with ``memory`` is an error.
    """
    if kind == "memory":
        if address is not None:
            raise ValueError(
                "open_queues: 'address' is only used for queue kind 'zmq'."
            )
        return [Queue(name, feeds, age_rate) for name, feeds in specs], None

    if kind == "zmq":
        from hoppers.core.zmq_queue import ZmqBroker, ZmqQueue

        broker = ZmqBroker(address or "tcp://127.0.0.1:*")
        queues: list[SessionQueue] = [
            ZmqQueue(name, feeds, broker=broker, age_rate=age_rate)
            for name, feeds in specs
        ]
        return queues, broker

    known = ", ".join(f"'{n}'" for n in _QUEUE_KINDS)
    raise ValueError(
        f"open_queues: unknown queue kind {kind!r}. Known kinds: {known}."
    )


def connect_queue(
    kind: str,
    *,
    name: str,
    feeds: str,
    age_rate: float = 1.0,
    address: str | None = None,
    broker: Any = None,
) -> SessionQueue:
    """Create one queue of *kind*.

    ``memory`` is the in-process aging queue. ``zmq`` is ZeroMQ.

    *   No ``address`` and no ``broker``: start a broker for this queue.
    *   ``broker``: attach to a broker this process already owns.
    *   ``address`` and no ``broker``: connect to a broker that is already
        bound there (another process, or a broker started here).

    Pass ``address`` or ``broker`` for ``zmq``, not both. ``address`` with
    ``memory`` is an error.
    """
    if kind == "zmq" and broker is not None:
        if address is not None:
            raise ValueError(
                "connect_queue: pass 'address' or 'broker', not both."
            )
        from hoppers.core.zmq_queue import ZmqQueue

        return ZmqQueue(name, feeds, broker=broker, age_rate=age_rate)

    if kind == "zmq" and address is not None:
        from hoppers.core.zmq_queue import ZmqQueue

        return ZmqQueue(name, feeds, address=address, age_rate=age_rate)

    queues, _backend = open_queues(
        kind, [(name, feeds)], age_rate=age_rate, address=address
    )
    return queues[0]
