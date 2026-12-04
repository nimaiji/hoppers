"""Tests for hoppers.Memory with the built-in InMemoryStore."""

import pytest

import hoppers as hop
from hoppers.core.session import Session
from hoppers.memory import InMemoryStore, Memory, MemoryStore
from tests.fakes import HashEmbedder


_MODE = {"value": "embedder"}


@pytest.fixture(autouse=True, params=["embedder", "words"])
def _set_mode(request: pytest.FixtureRequest) -> None:
    _MODE["value"] = request.param


def _store() -> InMemoryStore:
    """Every test runs twice: ranked by embeddings and by word overlap."""
    return InMemoryStore(HashEmbedder() if _MODE["value"] == "embedder" else None)


def _session(id: str) -> Session:
    return Session(id, role="guard", instruction=".")


# ---------------------------------------------------------------------------
# Write and read back
# ---------------------------------------------------------------------------


async def test_write_then_read_returns_stored_text() -> None:
    mem = Memory(_store())
    s = _session("npc-1")
    await mem.write(s, "The guard found a suspicious crate near the east gate.")
    result = await mem.read(s, "guard east gate")
    assert "suspicious crate" in result


async def test_read_returns_string() -> None:
    mem = Memory(_store())
    s = _session("npc-1")
    await mem.write(s, "some text")
    result = await mem.read(s, "some text")
    assert isinstance(result, str)


# ---------------------------------------------------------------------------
# Unknown session returns empty string
# ---------------------------------------------------------------------------


async def test_unknown_session_returns_empty_string() -> None:
    mem = Memory(_store())
    s_known = _session("npc-1")
    s_unknown = _session("npc-99")
    await mem.write(s_known, "this belongs to npc-1")
    result = await mem.read(s_unknown, "npc-1")
    assert result == ""


async def test_empty_store_returns_empty_string() -> None:
    mem = Memory(_store())
    s = _session("npc-1")
    result = await mem.read(s, "anything")
    assert result == ""


# ---------------------------------------------------------------------------
# No cross-session leakage
# ---------------------------------------------------------------------------


async def test_session_isolation() -> None:
    mem = Memory(_store())
    s1 = _session("alice")
    s2 = _session("bob")

    await mem.write(s1, "Alice's secret note.")
    await mem.write(s2, "Bob's private note.")

    result_alice = await mem.read(s1, "secret note")
    result_bob = await mem.read(s2, "private note")

    assert "Alice" in result_alice
    assert "Alice" not in result_bob
    assert "Bob" in result_bob
    assert "Bob" not in result_alice


# ---------------------------------------------------------------------------
# Multiple writes accumulate
# ---------------------------------------------------------------------------


async def test_multiple_writes_all_retrievable() -> None:
    mem = Memory(_store(), k=10)
    s = _session("npc-1")
    await mem.write(s, "First event: the guard spotted a thief.")
    await mem.write(s, "Second event: the guard raised an alarm.")
    result = await mem.read(s, "guard event")
    assert "First event" in result or "Second event" in result


# ---------------------------------------------------------------------------
# Public API exports
# ---------------------------------------------------------------------------


def test_memory_exported_from_hoppers() -> None:
    assert hop.Memory is Memory


def test_default_store_is_in_memory() -> None:
    mem = Memory()
    assert isinstance(mem.store, InMemoryStore)
    assert isinstance(mem.store, MemoryStore)


async def test_best_match_comes_first() -> None:
    mem = Memory(_store(), k=1)
    s = _session("npc-1")
    await mem.write(s, "The baker sells fresh bread every morning.")
    await mem.write(s, "The blacksmith repairs swords and shields.")
    assert "blacksmith" in await mem.read(s, "who repairs swords")
    assert "baker" in await mem.read(s, "fresh bread morning")


async def test_custom_store_is_used() -> None:
    class ListStore:
        def __init__(self) -> None:
            self.rows: list[tuple[str, str]] = []

        async def add(self, session_id: str, text: str) -> None:
            self.rows.append((session_id, text))

        async def search(self, session_id: str, query: str, k: int) -> list[str]:
            return [t for sid, t in self.rows if sid == session_id][:k]

    store = ListStore()
    mem = Memory(store)
    s = _session("x")
    await mem.write(s, "note")
    assert store.rows == [("x", "note")]
    assert await mem.read(s, "anything") == "note"
