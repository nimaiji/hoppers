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
    the session has any.
    """

    def __init__(self, embedder: Embedder | None = None) -> None:
        self.embedder = embedder
        self._entries: dict[str, list[_Entry]] = defaultdict(list)

    async def add(self, session_id: str, text: str) -> None:
        entry = _Entry(text=text, words=_words(text))
        if self.embedder is not None:
            entry.vector = (await self.embedder.embed([text]))[0]
        self._entries[session_id].append(entry)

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
