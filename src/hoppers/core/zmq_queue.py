"""ZeroMQ queue: the same aging-priority handoff, across a socket.

One :class:`ZmqBroker` owns the heaps. Queues in this process attach with
``broker=``. A queue in another process attaches with ``address=`` and
speaks the same JSON frames. Sessions are serialized on the wire. When
this process both puts and gets a session, it gets the original object
back; the wire copy is only the snapshot.

Priority used for aging is the value captured at ``put``. The broker
cannot see later mutations of the sender's object.
"""

from __future__ import annotations

import asyncio
import contextlib
import heapq
import itertools
import json
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

import zmq
import zmq.asyncio

from hoppers.core.session import Session

# Identity prefix of DEALER sockets opened by queues that live in the
# broker's own process.  A session put from this process travels as a small
# stub (no history); the broker expands it to the full wire form only when
# it hands the session to a socket without this prefix (another process).
_LOCAL_PREFIX = b"hoppers-local:"
_LOCAL_KEY = "_local"


@dataclass
class _Waiter:
    identity: bytes


@dataclass(order=True)
class _WireEntry:
    neg_priority: float
    arrival_index: int
    arrival_time: float = field(compare=False)
    payload: dict[str, Any] = field(compare=False)


@dataclass
class _QueueState:
    age_rate: float
    heap: list[_WireEntry] = field(default_factory=list)
    waiters: list[_Waiter] = field(default_factory=list)
    counter: itertools.count = field(default_factory=itertools.count)  # type: ignore[assignment]


def _effective(state: _QueueState, entry: _WireEntry, now: float) -> float:
    elapsed = now - entry.arrival_time
    return float(entry.payload["priority"]) + state.age_rate * elapsed


class ZmqBroker:
    """Binds a ROUTER socket and keeps one aging heap per queue name.

    The socket is created on the running loop, on the first
    :meth:`ensure_serving` call. ``endpoint`` is set then.

    Parameters
    ----------
    address:
        ZeroMQ bind address. ``"tcp://127.0.0.1:*"`` asks the OS for a port.
    """

    def __init__(self, address: str = "tcp://127.0.0.1:*") -> None:
        self._address = address
        self.endpoint: str | None = None

        self._ctx: zmq.asyncio.Context | None = None
        self._socket: zmq.asyncio.Socket | None = None
        self._task: asyncio.Task[None] | None = None
        self._ready: asyncio.Event | None = None
        self._closed = False

        self._queues: dict[str, _QueueState] = {}
        # Sessions this process has put, keyed by id, so a later get can
        # hand the same object back instead of a deserialized copy.
        self._local: dict[str, Session] = {}

    @property
    def context(self) -> zmq.asyncio.Context:
        if self._ctx is None:
            raise RuntimeError("ZMQ broker is not started.")
        return self._ctx

    def remember(self, session: Session) -> None:
        """Keep *session* so a later get in this process returns it."""
        self._local[session.id] = session

    def recall(self, session_id: str) -> Session | None:
        """Return the local session object, if this process put it."""
        return self._local.get(session_id)

    def forget(self, session_id: str) -> None:
        """Drop the local object. The caller still holds it if they want it."""
        self._local.pop(session_id, None)

    def inspect_queue(self, name: str) -> dict[str, Any]:
        """Return a snapshot of one queue's heap without blocking.

        Reads the in-process heap directly; safe to call from any coroutine
        because ZeroMQ broker mutations only happen in the serve task.

        Returns the same structure as :meth:`~hoppers.core.queue.Queue.inspect`.
        """
        from hoppers.core.queue import _make_queue_snapshot

        state = self._queues.get(name)
        if state is None:
            return _make_queue_snapshot([])
        now = time.monotonic()
        sessions: list[dict[str, Any]] = []
        for entry in state.heap:
            age = now - entry.arrival_time
            ep = _effective(state, entry, now)
            sessions.append(
                {
                    "session_id": entry.payload.get("id", "?"),
                    "role": entry.payload.get("role", "?"),
                    "priority": float(entry.payload.get("priority", 0.0)),
                    "age_seconds": round(age, 3),
                    "effective_priority": round(ep, 3),
                }
            )
        sessions.sort(key=lambda x: x["effective_priority"], reverse=True)
        return _make_queue_snapshot(sessions)

    async def ensure_serving(self) -> None:
        """Bind and start the receive loop, if that has not happened yet."""
        if self._closed:
            raise RuntimeError("ZMQ broker is closed.")
        if self._task is None:
            self._ready = asyncio.Event()
            self._ctx = zmq.asyncio.Context()
            self._socket = self._ctx.socket(zmq.ROUTER)
            self._socket.setsockopt(zmq.LINGER, 0)
            try:
                self._socket.bind(self._address)
            except Exception:
                self._socket.close(linger=0)
                self._ctx.destroy(linger=0)
                self._socket = None
                self._ctx = None
                self._ready = None
                raise
            endpoint = self._socket.getsockopt(zmq.LAST_ENDPOINT)
            self.endpoint = (
                endpoint.decode() if isinstance(endpoint, bytes) else endpoint
            )
            self._task = asyncio.create_task(self.serve(), name="hoppers-zmq-broker")
        assert self._ready is not None
        await self._ready.wait()

    async def serve(self) -> None:
        """Read one request at a time and answer it, or park a get."""
        assert self._ready is not None and self._socket is not None
        self._ready.set()
        while True:
            parts = await self._socket.recv_multipart()
            if len(parts) < 2:
                continue
            ident, raw = parts[0], parts[-1]
            try:
                msg = json.loads(raw)
                replies = self._dispatch(msg, ident)
            except Exception as exc:  # noqa: BLE001
                replies = [(ident, {"ok": False, "error": str(exc)})]
            for rid, body in replies:
                body = self._for_receiver(rid, body)
                await self._socket.send_multipart(
                    [rid, json.dumps(body).encode()]
                )

    def _for_receiver(self, rid: bytes, body: dict[str, Any]) -> dict[str, Any]:
        """Expand a local stub to the full session for a remote receiver."""
        payload = body.get("session")
        if (
            not isinstance(payload, dict)
            or not payload.get(_LOCAL_KEY)
            or rid.startswith(_LOCAL_PREFIX)
        ):
            return body
        local = self._local.get(payload["id"])
        if local is None:
            return body
        # The session is frozen while it waits (the queue holds it), so
        # serializing it now gives the same result as at put time.
        full = local.to_dict()
        full["holder"] = payload.get("holder")
        return {**body, "session": full}

    async def aclose(self) -> None:
        """Stop the loop and destroy the context. Safe to call twice."""
        if self._closed:
            return
        self._closed = True
        task = self._task
        self._task = None
        if task is not None and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
        ctx = self._ctx
        self._ctx = None
        self._socket = None
        if ctx is not None:
            ctx.destroy(linger=0)

    # ------------------------------------------------------------------
    # Request handling (runs only on the serve task)
    # ------------------------------------------------------------------

    def _state(self, name: str, age_rate: float) -> _QueueState:
        state = self._queues.get(name)
        if state is None:
            state = _QueueState(age_rate=age_rate)
            self._queues[name] = state
        else:
            state.age_rate = age_rate
        return state

    def _enqueue(self, state: _QueueState, payload: dict[str, Any]) -> None:
        now = time.monotonic()
        # Effective priority is priority + age_rate * (now - arrival), so the
        # order of two waiting entries never changes: -(priority - age_rate *
        # arrival) is a fixed heap key and a pop is O(log n).
        entry = _WireEntry(
            neg_priority=-(float(payload["priority"]) - state.age_rate * now),
            arrival_index=next(state.counter),
            arrival_time=now,
            payload=payload,
        )
        heapq.heappush(state.heap, entry)

    def _pop_best(self, state: _QueueState, now: float) -> _WireEntry | None:
        if not state.heap:
            return None
        return heapq.heappop(state.heap)

    def _dispatch(
        self, msg: Any, ident: bytes
    ) -> list[tuple[bytes, dict[str, Any]]]:
        if not isinstance(msg, dict):
            return [(ident, {"ok": False, "error": "queue request must be a JSON object"})]
        op = msg.get("op")
        name = msg.get("queue")
        if not isinstance(name, str) or op not in ("put", "get", "try_get"):
            return [
                (
                    ident,
                    {
                        "ok": False,
                        "error": "queue request needs op 'put', 'get', or 'try_get' and a queue name",
                    },
                )
            ]
        state = self._state(name, float(msg.get("age_rate", 1.0)))
        now = time.monotonic()

        if op == "put":
            payload = msg.get("session")
            if not isinstance(payload, dict) or "id" not in payload or "priority" not in payload:
                return [(ident, {"ok": False, "error": "put requires a session payload"})]
            self._enqueue(state, payload)
            replies: list[tuple[bytes, dict[str, Any]]] = [(ident, {"ok": True})]
            if state.waiters:
                waiter = state.waiters.pop(0)
                entry = self._pop_best(state, time.monotonic())
                if entry is not None:
                    replies.append(
                        (
                            waiter.identity,
                            {
                                "ok": True,
                                "session": entry.payload,
                                "wait": time.monotonic() - entry.arrival_time,
                            },
                        )
                    )
                else:
                    # Nothing to hand over; the waiter stays parked.
                    state.waiters.insert(0, waiter)
            return replies

        entry = self._pop_best(state, now)
        if entry is not None:
            return [
                (
                    ident,
                    {
                        "ok": True,
                        "session": entry.payload,
                        "wait": now - entry.arrival_time,
                    },
                )
            ]
        if op == "try_get":
            return [(ident, {"ok": True, "session": None})]
        state.waiters.append(_Waiter(identity=ident))
        return []


class ZmqQueue:
    """A named queue on a :class:`ZmqBroker`.

    Parameters
    ----------
    name:
        Queue name. Becomes the session holder while the session waits.
        The broker uses this name to keep heaps apart.
    feeds:
        Agent role or tool pillar this queue supplies. Informational,
        same as :class:`~hoppers.core.queue.Queue`.
    broker:
        Broker this process owns. Omit it to connect as a client.
    address:
        Broker endpoint to connect to when this queue does not own the
        broker. Required if *broker* is omitted.
    age_rate:
        Priority units added per second of waiting. Sent with every
        request so the broker can age this queue.
    """

    def __init__(
        self,
        name: str,
        feeds: str,
        *,
        broker: ZmqBroker | None = None,
        address: str | None = None,
        age_rate: float = 1.0,
    ) -> None:
        if broker is None and address is None:
            raise ValueError("ZmqQueue needs a broker or an address.")
        self.name = name
        self.feeds = feeds
        self.age_rate = age_rate
        self._broker = broker
        self._address = address

        self._ctx: zmq.asyncio.Context | None = None
        self._sockets: dict[str, zmq.asyncio.Socket] = {}
        self._locks: dict[str, asyncio.Lock] = {}

    async def put(self, session: Session) -> None:
        """Serialize *session* onto this queue and claim it as holder."""
        session.acquire(self.name)
        if self._broker is not None:
            self._broker.remember(session)
        if self._broker is not None:
            # Same process as the broker: send only what the broker needs to
            # order the session.  History stays on the local object.
            payload: dict[str, Any] = {
                "id": session.id,
                "role": session.role,
                "priority": session.priority,
                "holder": self.name,
                _LOCAL_KEY: True,
            }
        else:
            payload = session.to_dict()
        try:
            await self._rpc(
                "put",
                {
                    "op": "put",
                    "queue": self.name,
                    "age_rate": self.age_rate,
                    "session": payload,
                },
            )
        except BaseException:
            if self._broker is not None:
                self._broker.forget(session.id)
            session.release()
            raise

    async def get(self, consumer: str) -> Session:
        """Wait for the next session and hand it to *consumer*."""
        session, _wait = await self.get_with_wait(consumer)
        return session

    async def get_with_wait(self, consumer: str) -> tuple[Session, float]:
        """Like :meth:`get`, plus seconds the session waited in the broker."""
        data = await self._rpc(
            "get",
            {"op": "get", "queue": self.name, "age_rate": self.age_rate},
        )
        return self._materialize(data, consumer)

    async def try_get(self, consumer: str) -> tuple[Session, float] | None:
        """Hand off the next session, or return ``None`` if none is waiting."""
        data = await self._rpc(
            "get",
            {"op": "try_get", "queue": self.name, "age_rate": self.age_rate},
        )
        if data.get("session") is None:
            return None
        return self._materialize(data, consumer)

    def _materialize(self, data: dict[str, Any], consumer: str) -> tuple[Session, float]:
        payload = data["session"]
        if payload.get(_LOCAL_KEY) and self._broker is not None:
            local = self._broker.recall(payload["id"])
            if local is not None:
                # Put from this process: the local object is current.
                local.release()
                local.acquire(consumer)
                return local, float(data["wait"])
        incoming = Session.from_dict(payload)
        local = self._broker.recall(incoming.id) if self._broker is not None else None
        if local is None:
            session = incoming
        else:
            local.replace_state(incoming)
            session = local
        session.release()
        session.acquire(consumer)
        return session, float(data["wait"])

    def inspect(self) -> dict[str, Any]:
        """Return a snapshot of waiting sessions without blocking.

        When this queue owns the broker (in-process), reads the heap
        directly.  When connecting to a remote broker, returns an empty
        snapshot because a socket round-trip would block the event loop.

        Returns the same structure as
        :meth:`~hoppers.core.queue.Queue.inspect`.
        """
        if self._broker is not None:
            return self._broker.inspect_queue(self.name)
        from hoppers.core.queue import _make_queue_snapshot
        return _make_queue_snapshot([])

    async def aclose(self) -> None:
        """Close this queue's sockets and, if we own it, the broker.

        Several queues share one broker. The first close stops it; the
        rest only drop their own sockets.
        """
        for sock in self._sockets.values():
            with contextlib.suppress(Exception):
                sock.close(linger=0)
        self._sockets.clear()
        if self._broker is not None:
            await self._broker.aclose()
        elif self._ctx is not None:
            self._ctx.destroy(linger=0)
            self._ctx = None

    async def _rpc(self, kind: str, msg: dict[str, Any]) -> dict[str, Any]:
        body = json.dumps(msg).encode()
        sock, lock = await self._socket_for(kind)
        async with lock:
            await sock.send(body)
            raw = await sock.recv()
        data = json.loads(raw)
        if not data.get("ok"):
            raise RuntimeError(data.get("error", "zmq queue request failed"))
        return data

    async def _socket_for(self, kind: str) -> tuple[zmq.asyncio.Socket, asyncio.Lock]:
        # put and get use different sockets so a waiting get cannot block a put.
        if self._broker is not None:
            await self._broker.ensure_serving()
            ctx = self._broker.context
            endpoint = self._broker.endpoint
        else:
            if self._ctx is None:
                self._ctx = zmq.asyncio.Context()
            ctx = self._ctx
            endpoint = self._address
        if endpoint is None:
            raise RuntimeError("ZMQ queue has no broker endpoint.")

        sock = self._sockets.get(kind)
        if sock is None:
            sock = ctx.socket(zmq.DEALER)
            sock.setsockopt(zmq.LINGER, 0)
            if self._broker is not None:
                sock.setsockopt(
                    zmq.IDENTITY, _LOCAL_PREFIX + uuid.uuid4().hex.encode()
                )
            sock.connect(endpoint)
            self._sockets[kind] = sock
            self._locks[kind] = asyncio.Lock()
        return sock, self._locks[kind]

    def __repr__(self) -> str:  # pragma: no cover
        return f"ZmqQueue(name={self.name!r}, feeds={self.feeds!r})"
