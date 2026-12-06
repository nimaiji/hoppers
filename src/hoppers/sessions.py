"""Session stores: keep sessions outside the process so they survive restarts.

A store holds each session's history, short memory and instruction.  With
``hoppers serve`` it lets any replica serve any session.

    store = SQLiteSessionStore("sessions.db", ttl=7 * 86400)
    session = await store.load("alice") or app.session("alice", role="npc", instruction="...")
    await app.submit(session, "hello")
    await store.save(session)

Saves are checked against a version number.  If another process saved the
session after you loaded it, :meth:`save` raises :class:`SessionConflict`
instead of overwriting that work.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
import threading
import time
from typing import Protocol, runtime_checkable

from hoppers.core.session import Session


class SessionConflict(RuntimeError):
    """The stored session changed since it was loaded."""


@runtime_checkable
class SessionStore(Protocol):
    """What the runtime needs from a session database."""

    async def load(self, session_id: str) -> Session | None:
        """Return the stored session, or ``None`` when absent or expired."""
        ...

    async def save(self, session: Session) -> None:
        """Write *session*. Raises :class:`SessionConflict` on a stale version."""
        ...

    async def delete(self, session_id: str) -> None:
        """Remove a session. Missing ids are ignored."""
        ...

    # Optional, used by hoppers.snapshot: ``async def export_all(self) -> list[dict]``
    # (every stored session as ``Session.to_dict()``) and
    # ``async def import_all(self, rows: list[dict], *, replace: bool) -> None``.


def _dump(session: Session) -> str:
    d = session.to_dict()
    d["holder"] = None
    return json.dumps(d)


def _load(data: str, version: int) -> Session:
    session = Session.from_dict(json.loads(data))
    session._holder = None
    session.version = version
    return session


class InMemorySessionStore:
    """A process-local store. Useful in tests; it does not survive a restart."""

    def __init__(self, ttl: float | None = None) -> None:
        self.ttl = ttl
        self._rows: dict[str, tuple[str, int, float]] = {}

    async def load(self, session_id: str) -> Session | None:
        row = self._rows.get(session_id)
        if row is None or (self.ttl is not None and time.time() - row[2] > self.ttl):
            return None
        return _load(row[0], row[1])

    async def save(self, session: Session) -> None:
        row = self._rows.get(session.id)
        current = row[1] if row else 0
        if current != session.version:
            raise SessionConflict(session.id)
        session.version = current + 1
        self._rows[session.id] = (_dump(session), session.version, time.time())

    async def delete(self, session_id: str) -> None:
        self._rows.pop(session_id, None)

    async def export_all(self) -> list[dict]:
        """Every live session as ``Session.to_dict()``, for snapshots."""
        return [json.loads(r[0]) for r in self._rows.values()]

    async def import_all(self, rows: list[dict], *, replace: bool = True) -> None:
        """Write sessions from a snapshot. With *replace*, drop all others first."""
        if replace:
            self._rows.clear()
        for d in rows:
            self._rows[d["id"]] = (json.dumps(d), 1, time.time())

    def __len__(self) -> int:
        return len(self._rows)


class SQLiteSessionStore:
    """Sessions in a SQLite file (standard library, no extra install).

    Safe for several processes on one machine, and for replicas that share a
    volume.  For replicas on separate machines use a networked store.

    Parameters
    ----------
    path:
        Database file, created if missing.
    ttl:
        Seconds a session is kept after its last save.  Older ones are
        invisible to :meth:`load` and removed by :meth:`purge`.  ``None``
        keeps them forever.
    """

    def __init__(self, path: str, *, ttl: float | None = None) -> None:
        self.ttl = ttl
        self._lock = threading.Lock()
        self._db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA busy_timeout=5000")
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS sessions ("
            "id TEXT PRIMARY KEY, data TEXT NOT NULL, version INTEGER NOT NULL, updated REAL NOT NULL)"
        )
        self._db.execute("CREATE INDEX IF NOT EXISTS sessions_updated ON sessions(updated)")

    def _run(self, sql: str, args: tuple = ()):
        with self._lock:
            cur = self._db.execute(sql, args)
            return cur.fetchall(), cur.rowcount

    async def load(self, session_id: str) -> Session | None:
        rows, _ = await asyncio.to_thread(
            self._run, "SELECT data, version, updated FROM sessions WHERE id=?", (session_id,)
        )
        if not rows:
            return None
        data, version, updated = rows[0]
        if self.ttl is not None and time.time() - updated > self.ttl:
            return None
        return _load(data, version)

    async def save(self, session: Session) -> None:
        data, now = _dump(session), time.time()
        if session.version == 0:
            sql = "INSERT INTO sessions(id, data, version, updated) VALUES (?, ?, 1, ?) ON CONFLICT(id) DO NOTHING"
            args: tuple = (session.id, data, now)
        else:
            sql = "UPDATE sessions SET data=?, version=version+1, updated=? WHERE id=? AND version=?"
            args = (data, now, session.id, session.version)
        _, changed = await asyncio.to_thread(self._run, sql, args)
        if changed != 1:
            raise SessionConflict(session.id)
        session.version += 1

    async def delete(self, session_id: str) -> None:
        await asyncio.to_thread(self._run, "DELETE FROM sessions WHERE id=?", (session_id,))

    async def export_all(self) -> list[dict]:
        """Every live session as ``Session.to_dict()``, for snapshots."""
        rows, _ = await asyncio.to_thread(self._run, "SELECT data, updated FROM sessions ORDER BY id")
        now = time.time()
        return [json.loads(d) for d, u in rows if self.ttl is None or now - u <= self.ttl]

    async def import_all(self, rows: list[dict], *, replace: bool = True) -> None:
        """Write sessions from a snapshot in one transaction.

        With *replace*, every other session is removed first.  Restored
        sessions start at version 1, so a process holding an older copy gets
        :class:`SessionConflict` on its next save.
        """
        now = time.time()

        def work() -> None:
            with self._lock:
                self._db.execute("BEGIN IMMEDIATE")
                try:
                    if replace:
                        self._db.execute("DELETE FROM sessions")
                    for d in rows:
                        self._db.execute(
                            "INSERT INTO sessions(id, data, version, updated) VALUES (?, ?, 1, ?) "
                            "ON CONFLICT(id) DO UPDATE SET data=excluded.data, "
                            "version=sessions.version+1, updated=excluded.updated",
                            (d["id"], json.dumps(d), now),
                        )
                    self._db.execute("COMMIT")
                except BaseException:
                    self._db.execute("ROLLBACK")
                    raise

        await asyncio.to_thread(work)

    async def purge(self) -> int:
        """Delete expired sessions. Returns how many were removed."""
        if self.ttl is None:
            return 0
        _, n = await asyncio.to_thread(
            self._run, "DELETE FROM sessions WHERE updated < ?", (time.time() - self.ttl,)
        )
        return n

    def close(self) -> None:
        self._db.close()
