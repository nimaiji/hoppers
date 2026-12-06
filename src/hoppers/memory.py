"""Long-term memory pillar: the ``Memory`` front, the store interface, and a built-in store."""

from __future__ import annotations

import math
import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol, Sequence, runtime_checkable

if TYPE_CHECKING:
    from hoppers.core.session import Session


# ---------------------------------------------------------------------------
# Interfaces
# ---------------------------------------------------------------------------


@runtime_checkable
class MemoryStore(Protocol):
    """What :class:`Memory` needs from a database.

    Implement these two methods to put long-term memory on any backend:
    a vector database, a relational table, a document store.
    """

    async def add(self, session_id: str, text: str) -> None:
        """Store *text* against *session_id*."""
        ...

    async def search(self, session_id: str, query: str, k: int) -> list[str]:
        """Return up to *k* stored texts for *session_id*, best match first.

        Return an empty list when nothing is stored for that session.
        """
        ...


@runtime_checkable
class Embedder(Protocol):
    """Turns texts into vectors.  See :func:`hoppers.connect_embedder`."""

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Return one vector per text, in order."""
        ...


# ---------------------------------------------------------------------------
# Built-in store
# ---------------------------------------------------------------------------


@dataclass
class _Entry:
    text: str
    vector: list[float] | None = None
    words: frozenset[str] = field(default_factory=frozenset)


_WORD = re.compile(r"\w+")


def _words(text: str) -> frozenset[str]:
    return frozenset(w.lower() for w in _WORD.findall(text))


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=False))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


class InMemoryStore:
    """A process-local :class:`MemoryStore`, kept per session.

    With an *embedder*, texts are ranked by cosine similarity of their
    embeddings.  Without one, they are ranked by word overlap with the
    query, newest first on ties.  Either way every stored text of the
    session is a candidate, so a read returns up to ``k`` texts whenever
    the session has any.  With *max_per_session*, the oldest texts of a
    session are dropped once it holds more than that many.
    """

    def __init__(self, embedder: Embedder | None = None, *, max_per_session: int | None = None) -> None:
        self.embedder = embedder
        self.max_per_session = max_per_session
        self._entries: dict[str, list[_Entry]] = defaultdict(list)

    async def add(self, session_id: str, text: str) -> None:
        entry = _Entry(text=text, words=_words(text))
        if self.embedder is not None:
            entry.vector = (await self.embedder.embed([text]))[0]
        entries = self._entries[session_id]
        entries.append(entry)
        if self.max_per_session is not None and len(entries) > self.max_per_session:
            del entries[: len(entries) - self.max_per_session]  # drop the oldest

    async def search(self, session_id: str, query: str, k: int) -> list[str]:
        entries = self._entries.get(session_id)
        if not entries or k <= 0:
            return []
        if self.embedder is not None:
            qv = (await self.embedder.embed([query]))[0]
            scored = [
                (_cosine(qv, e.vector) if e.vector is not None else 0.0, i)
                for i, e in enumerate(entries)
            ]
        else:
            qw = _words(query)
            scored = [(len(qw & e.words) / (len(e.words) or 1), i) for i, e in enumerate(entries)]
        scored.sort(key=lambda s: (s[0], s[1]), reverse=True)
        return [entries[i].text for _score, i in scored[:k]]

    def __len__(self) -> int:
        return sum(len(v) for v in self._entries.values())

    async def export_all(self) -> list[dict]:
        """Every stored text as ``{"session_id", "text", "vector"}``, oldest first per session."""
        return [
            {"session_id": sid, "text": e.text, "vector": e.vector}
            for sid, entries in self._entries.items()
            for e in entries
        ]

    async def import_all(self, rows: list[dict], *, replace: bool = True) -> None:
        """Load texts from a snapshot. With *replace*, drop everything first."""
        if replace:
            self._entries.clear()
        for r in rows:
            self._entries[r["session_id"]].append(
                _Entry(text=r["text"], vector=r.get("vector"), words=_words(r["text"]))
            )


class SQLiteMemoryStore:
    """A durable :class:`MemoryStore` in a SQLite file (standard library).

    Ranking is the same as :class:`InMemoryStore`: cosine similarity with an
    *embedder*, word overlap without.  Each session keeps at most
    *max_per_session* texts; the oldest are deleted as new ones arrive.
    """

    def __init__(
        self, path: str, embedder: Embedder | None = None, *, max_per_session: int | None = 500
    ) -> None:
        import sqlite3
        import threading

        self.embedder = embedder
        self.max_per_session = max_per_session
        self._lock = threading.Lock()
        self._db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA busy_timeout=5000")
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS memories (id INTEGER PRIMARY KEY AUTOINCREMENT, "
            "session_id TEXT NOT NULL, text TEXT NOT NULL, vector TEXT)"
        )
        self._db.execute("CREATE INDEX IF NOT EXISTS memories_session ON memories(session_id, id)")

    def _run(self, sql: str, args: tuple = ()) -> list[tuple]:
        with self._lock:
            return self._db.execute(sql, args).fetchall()

    async def add(self, session_id: str, text: str) -> None:
        import asyncio
        import json

        vector = None
        if self.embedder is not None:
            vector = json.dumps((await self.embedder.embed([text]))[0])
        await asyncio.to_thread(
            self._run, "INSERT INTO memories(session_id, text, vector) VALUES (?, ?, ?)", (session_id, text, vector)
        )
        if self.max_per_session is not None:
            await asyncio.to_thread(
                self._run,
                "DELETE FROM memories WHERE session_id=? AND id NOT IN "
                "(SELECT id FROM memories WHERE session_id=? ORDER BY id DESC LIMIT ?)",
                (session_id, session_id, self.max_per_session),
            )

    async def search(self, session_id: str, query: str, k: int) -> list[str]:
        import asyncio
        import json

        if k <= 0:
            return []
        rows = await asyncio.to_thread(
            self._run, "SELECT text, vector FROM memories WHERE session_id=? ORDER BY id", (session_id,)
        )
        if not rows:
            return []
        if self.embedder is not None:
            qv = (await self.embedder.embed([query]))[0]
            scored = [
                (_cosine(qv, json.loads(v)) if v else 0.0, i) for i, (_t, v) in enumerate(rows)
            ]
        else:
            qw = _words(query)
            scored = []
            for i, (t, _v) in enumerate(rows):
                w = _words(t)
                scored.append((len(qw & w) / (len(w) or 1), i))
        scored.sort(key=lambda s: (s[0], s[1]), reverse=True)
        return [rows[i][0] for _score, i in scored[:k]]

    async def export_all(self) -> list[dict]:
        """Every stored text as ``{"session_id", "text", "vector"}``, oldest first per session."""
        import asyncio
        import json

        rows = await asyncio.to_thread(
            self._run, "SELECT session_id, text, vector FROM memories ORDER BY id"
        )
        return [
            {"session_id": sid, "text": t, "vector": json.loads(v) if v else None}
            for sid, t, v in rows
        ]

    async def import_all(self, rows: list[dict], *, replace: bool = True) -> None:
        """Load texts from a snapshot in one transaction. With *replace*, delete everything first."""
        import asyncio
        import json

        def work() -> None:
            with self._lock:
                self._db.execute("BEGIN IMMEDIATE")
                try:
                    if replace:
                        self._db.execute("DELETE FROM memories")
                    self._db.executemany(
                        "INSERT INTO memories(session_id, text, vector) VALUES (?, ?, ?)",
                        [
                            (r["session_id"], r["text"], json.dumps(r["vector"]) if r.get("vector") else None)
                            for r in rows
                        ],
                    )
                    self._db.execute("COMMIT")
                except BaseException:
                    self._db.execute("ROLLBACK")
                    raise

        await asyncio.to_thread(work)

    def close(self) -> None:
        self._db.close()


# ---------------------------------------------------------------------------
# Memory
# ---------------------------------------------------------------------------


class Memory:
    """Long-term memory, the fourth pillar.

    Distinct from the agent's KV cache handle and from a session's short
    memory.  ``read`` is called at the start of a turn; ``write`` is called
    when a session is compacted or ends.  This class does not decide *when*
    either happens — that belongs to the runtime.

    Parameters
    ----------
    store:
        Any :class:`MemoryStore`.  Defaults to a fresh
        :class:`InMemoryStore` without embeddings.
    k:
        Maximum number of stored texts to retrieve per ``read``.
    """

    def __init__(self, store: MemoryStore | None = None, *, k: int = 4) -> None:
        self.store: MemoryStore = store if store is not None else InMemoryStore()
        self._k = k

    async def write(self, session: Session, text: str) -> None:
        """Store *text* against *session*'s id."""
        await self.store.add(session.id, text)

    async def read(self, session: Session, query: str) -> str:
        """Return a relevant slice of long-term memory for this turn.

        Returns an empty string when nothing has been stored for this session.
        """
        texts = await self.store.search(session.id, query, self._k)
        return "\n".join(texts)
