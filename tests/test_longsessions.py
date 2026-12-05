"""Token-budget compaction, session stores, durable memory."""

import pytest

import hoppers as hop
from hoppers.core.session import Session
from tests.fakes import FakeChatModel, ai


def sess(n, size=40, tool_every=0):
    s = Session("s", role="npc", instruction="x")
    for i in range(n):
        s.history.append(hop.Message(author="user", content=f"q{i} " + "w" * size))
        s.history.append(hop.Message(author="agent", content=f"a{i} " + "w" * size))
    return s


async def test_under_budget_does_nothing():
    calls = []
    p = hop.TokenBudget(10_000, lambda prev, ms: calls.append(1) or "S")
    s = sess(3)
    assert await _run(p, s) is None
    assert not calls and len(s.history) == 6


async def _run(p, s):
    r = p.compact(s)
    if hasattr(r, "__await__"):
        r = await r
    return r


async def test_folds_oldest_keeps_tail_and_is_not_repeated():
    calls = []

    async def summ(prev, ms):
        calls.append(len(ms))
        return f"S{len(calls)}"

    p = hop.TokenBudget(100, summ, keep_recent_tokens=30)
    s = sess(10)
    assert await _run(p, s) == "S1"
    assert s.short_memory == "S1" and 0 < len(s.history) < 6
    assert s.history[-1].content.startswith("a9")
    assert await _run(p, s) is None  # now under budget: no second call
    assert calls == [20 - len(s.history)]


async def test_never_splits_tool_call_from_result():
    s = Session("s", role="npc", instruction="x")
    for i in range(6):
        s.history.append(hop.Message(author="user", content="u" * 200))
    s.history.append(hop.Message(author="agent", content="", tool_calls=[hop.ToolCall(name="t", id="1")]))
    s.history.append(hop.Message(author="tool", content="r" * 10, tool_call_id="1"))
    p = hop.TokenBudget(100, lambda prev, ms: "S", keep_recent_tokens=3)
    await _run(p, s)
    assert s.history[0].author != "tool"
    assert s.history[0].tool_calls  # the call came along with its result


async def test_clips_old_tool_results_before_folding():
    s = Session("s", role="npc", instruction="x")
    s.history.append(hop.Message(author="agent", content="", tool_calls=[hop.ToolCall(name="t", id="1")]))
    s.history.append(hop.Message(author="tool", content="r" * 4000, tool_call_id="1"))
    s.history.append(hop.Message(author="user", content="hi"))
    s.history.append(hop.Message(author="agent", content="yo"))
    folded = []
    p = hop.TokenBudget(300, lambda prev, ms: folded.append(1) or "S", keep_recent_tokens=10, clip_chars=100)
    assert await _run(p, s) is None
    assert not folded and len(s.history) == 4
    assert len(s.history[1].content) < 200 and "clipped" in s.history[1].content
    assert s.history[1].tool_call_id == "1"


async def test_summarizer_failure_keeps_history():
    async def boom(prev, ms):
        raise RuntimeError("down")

    p = hop.TokenBudget(100, boom, keep_recent_tokens=30)
    s = sess(10)
    assert await _run(p, s) is None
    assert len(s.history) == 20 and s.short_memory == ""


async def test_llm_summarizer_and_app_integration():
    fake = FakeChatModel(responses=[ai("reply")] * 20)
    summ_llm = FakeChatModel(responses=[ai("  the summary  ")] * 5)
    mem = hop.Memory()
    app = hop.App(
        {"npc": hop.Agent("Be brief.", llm=fake)},
        memory=mem,
        memory_policy=hop.TokenBudget(80, hop.LLMSummarizer(summ_llm), keep_recent_tokens=20),
    )
    s = app.session("s", role="npc", instruction="x")
    async with app:
        for i in range(6):
            await app.submit(s, f"message number {i} " + "z" * 60)
    assert s.short_memory == "the summary"
    assert len(s.history) < 12
    assert len(mem.store) >= 1


async def test_compacting_accepts_async_summarizer():
    async def summ(prev, ms):
        return "A"

    p = hop.Compacting(2, summ, keep_recent=1)
    s = sess(2)
    assert await _run(p, s) == "A" and len(s.history) == 1


@pytest.mark.parametrize("kind", ["memory", "sqlite"])
async def test_session_store_roundtrip_and_conflict(kind, tmp_path):
    store = hop.InMemorySessionStore() if kind == "memory" else hop.SQLiteSessionStore(str(tmp_path / "s.db"))
    assert await store.load("s") is None
    s = sess(1)
    s.short_memory = "mem"
    await store.save(s)
    a = await store.load("s")
    assert a.short_memory == "mem" and len(a.history) == 2 and a.version == 1 and a.holder is None
    b = await store.load("s")
    a.history.append(hop.Message(author="user", content="more"))
    await store.save(a)
    with pytest.raises(hop.SessionConflict):
        await store.save(b)
    with pytest.raises(hop.SessionConflict):  # creating over an existing one
        await store.save(sess(1))
    await store.delete("s")
    assert await store.load("s") is None


async def test_sqlite_survives_reopen_and_ttl(tmp_path):
    path = str(tmp_path / "s.db")
    st = hop.SQLiteSessionStore(path)
    await st.save(sess(2))
    st.close()
    st2 = hop.SQLiteSessionStore(path)
    assert len((await st2.load("s")).history) == 4
    st3 = hop.SQLiteSessionStore(path, ttl=-1)
    assert await st3.load("s") is None
    assert await st3.purge() == 1


async def test_sqlite_memory_store_cap_and_persistence(tmp_path):
    path = str(tmp_path / "m.db")
    m = hop.SQLiteMemoryStore(path, max_per_session=3)
    for t in ["apples are red", "bananas are yellow", "cats purr", "dogs bark"]:
        await m.add("s", t)
    assert sorted(await m.search("s", "x", 10)) == ["bananas are yellow", "cats purr", "dogs bark"]
    m.close()
    m2 = hop.SQLiteMemoryStore(path, max_per_session=3)
    assert (await m2.search("s", "cats", 1)) == ["cats purr"]
    assert await m2.search("other", "cats", 1) == []


async def test_inmemory_store_cap():
    m = hop.InMemoryStore(max_per_session=2)
    for t in "abc":
        await m.add("s", t)
    assert len(m) == 2


def test_serve_with_store_survives_restart(tmp_path):
    pytest.importorskip("starlette")
    from starlette.testclient import TestClient

    from hoppers.serve import create_service

    path = str(tmp_path / "s.db")

    def service(responses):
        app = hop.App({"npc": hop.Agent("Be brief.", llm=FakeChatModel(responses=responses))})
        return create_service(app, store=hop.SQLiteSessionStore(path))

    with TestClient(service([ai("one")])) as c:
        assert c.post("/v1/sessions/s1/turns", json={"input": "hi"}).json()["response"]["content"] == "one"
        assert "hoppers_sessions 0" in c.get("/metrics").text  # nothing held in the process
    with TestClient(service([ai("two")])) as c:  # a "new replica"
        assert c.post("/v1/sessions/s1/turns", json={"input": "again"}).json()["response"]["content"] == "two"
    st = hop.SQLiteSessionStore(path)
    import asyncio

    stored = asyncio.run(st.load("s1"))
    assert [m.content for m in stored.history] == ["hi", "one", "again", "two"]
