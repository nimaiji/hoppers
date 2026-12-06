import asyncio
import gzip
import json

import pytest

import hoppers as hop
from hoppers.cli import main as cli_main
from hoppers.core.message import Message
from hoppers.snapshot import Snapshot, SnapshotError
from hoppers.toolchain import KeyValueStore
from tests.fakes import FakeChatModel, ai


def make_app(**kw):
    return hop.App({"npc": hop.Agent("Be brief.", llm=FakeChatModel(responses=[ai("hi")] * 20))}, **kw)


def session(app, sid, text="hello"):
    s = app.session(sid, role="npc", instruction="guard")
    s.history.append(Message(author="user", content=text))
    s.short_memory = f"summary of {sid}"
    return s


async def test_roundtrip_all_sections(tmp_path):
    app = make_app(memory=hop.Memory(hop.InMemoryStore()))
    await app._memory.write(session(app, "a"), "likes tea")
    sessions = {"a": session(app, "a"), "b": session(app, "b", "yo")}
    kv = KeyValueStore()
    kv.set("k", "v")
    snap = await hop.snapshot(app, sessions=sessions, extras={"kv": kv})
    assert snap.counts() == {"sessions": 2, "memory": 1, "extras.kv": 1}
    path = snap.save(tmp_path / "x.hsnap")

    app2 = make_app(memory=hop.Memory(hop.InMemoryStore()))
    sessions2 = {"old": session(app2, "old")}
    kv2 = KeyValueStore()
    kv2.set("stale", "1")
    done = await hop.restore(Snapshot.load(path), app2, sessions=sessions2, extras={"kv": kv2})
    assert done == {"sessions": 2, "memory": 1, "extras.kv": 1}
    assert set(sessions2) == {"a", "b"}  # replace drops "old"
    assert sessions2["b"].history[0].content == "yo"
    assert sessions2["a"].short_memory == "summary of a"
    assert kv2.data == {"k": "v"}
    assert await app2._memory.store.search("a", "tea", 3) == ["likes tea"]


async def test_merge_keeps_existing():
    app = make_app()
    snap = await hop.snapshot(app, sessions={"a": session(app, "a", "new")})
    target = {"a": session(app, "a", "old"), "z": session(app, "z")}
    await hop.restore(snap, app, sessions=target, replace=False)
    assert set(target) == {"a", "z"} and target["a"].history[0].content == "new"


async def test_sqlite_stores_roundtrip(tmp_path):
    app = make_app()
    src = hop.SQLiteSessionStore(str(tmp_path / "s.db"))
    await src.save(session(app, "a"))
    mem = hop.SQLiteMemoryStore(str(tmp_path / "m.db"))
    await mem.add("a", "fact one")
    snap = await hop.snapshot(app, sessions=src, memory=mem)

    dst = hop.SQLiteSessionStore(str(tmp_path / "s2.db"))
    await dst.save(session(app, "junk"))
    mem2 = hop.SQLiteMemoryStore(str(tmp_path / "m2.db"))
    await hop.restore(snap, app, sessions=dst, memory=mem2)
    assert await dst.load("junk") is None
    got = await dst.load("a")
    assert got is not None and got.history[0].content == "hello" and got.version == 1
    assert await mem2.search("a", "fact", 2) == ["fact one"]
    stale = await src.load("a")  # a process holding an older copy conflicts after restore
    await dst.save(got)  # fine, matching version
    stale.version = 1
    with pytest.raises(hop.SessionConflict):
        await dst.save(stale)


async def test_restore_checks_before_changing():
    app = make_app()
    other = hop.App({"merchant": hop.Agent("x", llm=FakeChatModel(responses=[ai("a")]))})
    snap = await hop.snapshot(other, sessions={"m": other.session("m", role="merchant", instruction="")})
    target = {"keep": session(app, "keep")}
    with pytest.raises(SnapshotError, match="roles"):
        await hop.restore(snap, app, sessions=target)
    assert set(target) == {"keep"}
    with pytest.raises(SnapshotError, match="no target"):
        await hop.restore(snap, other)
    assert await hop.restore(snap, other, partial=True) == {}


def test_file_damage_and_format(tmp_path):
    snap = Snapshot({"sessions": []})
    data = snap.dumps()
    assert Snapshot.loads(data).sections == {"sessions": []}
    doc = json.loads(gzip.decompress(data))
    doc["sections"]["sessions"] = [{"id": "evil"}]
    with pytest.raises(SnapshotError, match="checksum"):
        Snapshot.loads(gzip.compress(json.dumps(doc).encode()))
    doc = json.loads(gzip.decompress(data))
    doc["version"] = 99
    with pytest.raises(SnapshotError, match="newer"):
        Snapshot.loads(json.dumps(doc).encode())
    with pytest.raises(SnapshotError):
        Snapshot.loads(b"garbage")
    p = snap.save(tmp_path / "plain.json")
    assert json.loads(p.read_text())["format"] == "hoppers-snapshot"
    assert Snapshot.load(p).sections == snap.sections


async def test_identical_state_gives_identical_file():
    app = make_app()
    a_sess = session(app, "a")
    a = await hop.snapshot(app, sessions={"a": a_sess})
    b = await hop.snapshot(app, sessions={"a": a_sess})
    a.created = b.created
    assert a.dumps() == b.dumps()


# -- CLI on files ------------------------------------------------------------


def test_cli_files_roundtrip(tmp_path, capsys):
    app = make_app()
    sdb, mdb, kvp = (str(tmp_path / n) for n in ("s.db", "m.db", "kv.json"))

    async def seed():
        st = hop.SQLiteSessionStore(sdb)
        await st.save(session(app, "a"))
        st.close()
        m = hop.SQLiteMemoryStore(mdb)
        await m.add("a", "remember")
        m.close()

    asyncio.run(seed())
    KeyValueStore(kvp).set("k", "v")
    out = str(tmp_path / "b.hsnap")
    flags = ["--session-db", sdb, "--memory-db", mdb, "--kv", kvp]
    assert cli_main(["snapshot", "-o", out, *flags]) == 0
    assert "'sessions': 1" in capsys.readouterr().out

    new = [str(tmp_path / "n" / n) for n in ("s.db", "m.db", "kv.json")]
    (tmp_path / "n").mkdir()
    assert cli_main(["restore", out, "--session-db", new[0], "--memory-db", new[1], "--kv", new[2]]) == 0
    assert KeyValueStore(new[2]).get("k") == "v"
    assert asyncio.run(hop.SQLiteSessionStore(new[0]).load("a")) is not None
    with pytest.raises(SystemExit):
        cli_main(["restore", out, "--session-db", new[0]])  # memory and kv sections have no target
    assert cli_main(["restore", out, "--session-db", new[0], "--partial"]) == 0


# -- HTTP --------------------------------------------------------------------

pytest.importorskip("fastapi")
from starlette.testclient import TestClient  # noqa: E402

from hoppers.serve import create_service  # noqa: E402

AUTH = {"Authorization": "Bearer s3cret"}


def served(**kw):
    app = make_app(memory=hop.Memory(hop.InMemoryStore()))
    kv = KeyValueStore()
    return app, kv, create_service(app, extras={"kv": kv}, admin_token="s3cret", **kw)


def test_routes_absent_without_token():
    app = make_app()
    with TestClient(create_service(app)) as c:
        assert c.get("/v1/snapshot").status_code in (404, 405)


def test_http_requires_token():
    _, _, service = served()
    with TestClient(service) as c:
        assert c.get("/v1/snapshot").status_code == 401
        assert c.get("/v1/snapshot", headers={"Authorization": "Bearer nope"}).status_code == 401
        assert c.put("/v1/snapshot", content=b"x").status_code == 401


def test_http_snapshot_and_restore_in_memory_sessions():
    app, kv, service = served()
    with TestClient(service) as c:
        c.post("/v1/sessions/s1/turns", json={"input": "hi"})
        c.post("/v1/sessions/s2/turns", json={"input": "hi"})
        kv.set("world", "day 1")
        r = c.get("/v1/snapshot", headers=AUTH)
        assert r.status_code == 200 and "attachment" in r.headers["content-disposition"]
        assert json.loads(r.headers["x-hoppers-counts"])["sessions"] == 2
        blob = r.content
        # drift away from the snapshot
        c.post("/v1/sessions/s3/turns", json={"input": "hi"})
        kv.set("world", "day 9")
        assert "hoppers_sessions 3" in c.get("/metrics").text
        r = c.put("/v1/snapshot", content=blob, headers=AUTH)
        assert r.status_code == 200, r.text
        assert r.json()["restored"]["sessions"] == 2
        assert "hoppers_sessions 2" in c.get("/metrics").text
        assert kv.get("world") == "day 1"
        # restored session keeps its history: next turn sees 2 earlier messages
        assert c.post("/v1/sessions/s1/turns", json={"input": "again"}).status_code == 200
        assert c.put("/v1/snapshot", content=b"junk", headers=AUTH).status_code == 400
        assert c.put("/v1/snapshot?mode=bogus", content=blob, headers=AUTH).status_code == 400


def test_http_with_session_store(tmp_path):
    app = make_app()
    store = hop.SQLiteSessionStore(str(tmp_path / "s.db"))
    service = create_service(app, store=store, admin_token="s3cret")
    with TestClient(service) as c:
        c.post("/v1/sessions/a/turns", json={"input": "hi"})
        blob = c.get("/v1/snapshot", headers=AUTH).content
        c.post("/v1/sessions/b/turns", json={"input": "hi"})
        assert c.put("/v1/snapshot", content=blob, headers=AUTH).status_code == 200
    assert asyncio.run(store.load("b")) is None and asyncio.run(store.load("a")) is not None


async def test_snapshot_pauses_turns_and_waits_for_running_ones():
    import httpx

    gate = asyncio.Event()
    started = asyncio.Event()

    class Slow(FakeChatModel):
        async def complete(self, prompt, tools=()):
            started.set()
            await gate.wait()
            return await super().complete(prompt, tools)

    app = hop.App({"npc": hop.Agent("x", llm=Slow(responses=[ai("done")]))})
    service = create_service(app, admin_token="s3cret")
    async with service.router.lifespan_context(service):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=service), base_url="http://t") as c:
            turn = asyncio.create_task(c.post("/v1/sessions/a/turns", json={"input": "hi"}))
            await started.wait()
            # a turn is running and wait is short: refused, nothing paused afterwards
            r = await c.get("/v1/snapshot?wait=0.1", headers=AUTH)
            assert r.status_code == 503
            # a long-waiting snapshot pauses new turns and completes after the running one
            snap = asyncio.create_task(c.get("/v1/snapshot?wait=5", headers=AUTH))
            await asyncio.sleep(0.2)
            assert (await c.post("/v1/sessions/b/turns", json={"input": "hi"})).status_code == 503
            gate.set()
            assert (await turn).status_code == 200
            r = await snap
            assert r.status_code == 200
            counts = json.loads(r.headers["x-hoppers-counts"])
            assert counts["sessions"] == 1  # the finished turn is in, the refused one is not
            assert Snapshot.loads(r.content).sections["sessions"][0]["history"]


def test_python_api_on_service():
    app, kv, service = served()
    with TestClient(service) as c:
        c.post("/v1/sessions/s1/turns", json={"input": "hi"})
        loop_result = c.portal.call(service.snapshot)
        assert loop_result.counts()["sessions"] == 1
        done = c.portal.call(service.restore, loop_result)
        assert done["sessions"] == 1
