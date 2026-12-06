import json
import time

import pytest

pytest.importorskip("fastapi")
from starlette.testclient import TestClient

import hoppers as hop
from hoppers.memory import Memory
from hoppers.serve import create_service
from tests.fakes import FakeChatModel, ai
from tests.test_swarm import Scripted, basic

H = {"Authorization": "Bearer sekrit"}


def make(responses=(), **kw):
    @hop.tool
    def lookup(q: str) -> str:
        """Look something up."""
        return q

    app = hop.App({"npc": hop.Agent("Be brief.", llm=FakeChatModel(responses=list(responses)))},
                  [lookup], memory=kw.pop("memory", None))
    return app, create_service(app, admin_token="sekrit", **kw)


def test_admin_routes_absent_without_token():
    app = hop.App({"npc": hop.Agent("x", llm=FakeChatModel(responses=[ai("a")]))})
    with TestClient(create_service(app)) as c:
        assert c.get("/v1/admin/info").status_code == 404
        assert c.get("/openapi.json").status_code == 404


def test_every_admin_route_needs_the_token():
    app, service = make()
    with TestClient(service) as c:
        for method, path in [("GET", "/v1/admin/info"), ("GET", "/v1/admin/sessions"), ("POST", "/v1/admin/drain"),
                             ("GET", "/v1/admin/openapi.json"), ("POST", "/v1/admin/swarms"), ("DELETE", "/v1/admin/sessions/x")]:
            assert c.request(method, path).status_code == 401, path
            r = c.request(method, path, headers={"Authorization": "Bearer nope"})
            assert r.status_code == 401, path
        assert c.get("/v1/admin/info", headers=H).status_code == 200
        assert "/v1/admin/swarms" in c.get("/v1/admin/openapi.json", headers=H).json()["paths"]


def test_overview_endpoints():
    app, service = make([ai("hi", prompt_tokens=10, cached_tokens=5)])
    with TestClient(service) as c:
        c.post("/v1/sessions/s1/turns", json={"input": "yo"})
        info = c.get("/v1/admin/info", headers=H).json()
        assert info["roles"] == ["npc"] and info["sessions"] == 1 and info["draining"] is False
        assert c.get("/v1/admin/config", headers=H).json()["session_store"] == "in-process"
        st = c.get("/v1/admin/stats", headers=H).json()
        assert st["turns_ok"] == 1 and st["cache_hit_ratio"] == 0.5
        ag = c.get("/v1/admin/agents", headers=H).json()
        assert ag[0]["role"] == "npc" and ag[0]["instructions"] == "Be brief."
        names = [t["name"] for t in c.get("/v1/admin/tools", headers=H).json()]
        assert "lookup" in names
        assert "agent:npc" in c.get("/v1/admin/queues", headers=H).json()["queues"]


def test_drain_and_resume():
    app, service = make([ai("a"), ai("b")])
    with TestClient(service) as c:
        assert c.post("/v1/admin/drain", headers=H).json()["draining"] is True
        assert c.get("/readyz").status_code == 503
        assert c.post("/v1/sessions/s/turns", json={"input": "x"}).status_code == 503
        c.post("/v1/admin/resume", headers=H)
        assert c.get("/readyz").status_code == 200
        assert c.post("/v1/sessions/s/turns", json={"input": "x"}).status_code == 200


@pytest.mark.parametrize("db", [False, True])
def test_sessions_list_get_delete(tmp_path, db):
    kw = {}
    if db:
        from hoppers.sessions import SQLiteSessionStore

        kw["store"] = SQLiteSessionStore(str(tmp_path / "s.db"))
    app, service = make([ai("a"), ai("b")], **kw)
    with TestClient(service) as c:
        for sid in ("a", "b"):
            c.post(f"/v1/sessions/{sid}/turns", json={"input": "hello"})
        body = c.get("/v1/admin/sessions", headers=H).json()
        assert body["total"] == 2 and {s["id"] for s in body["sessions"]} == {"a", "b"}
        assert c.get("/v1/admin/sessions?limit=1", headers=H).json()["sessions"].__len__() == 1
        s = c.get("/v1/admin/sessions/a", headers=H).json()
        assert s["role"] == "npc" and [m["content"] for m in s["history"]][0] == "hello"
        assert c.delete("/v1/admin/sessions/a", headers=H).json() == {"deleted": "a"}
        assert c.get("/v1/admin/sessions/a", headers=H).status_code == 404
        assert c.delete("/v1/admin/sessions/a", headers=H).status_code == 404
        assert c.get("/v1/admin/sessions", headers=H).json()["total"] == 1


def test_memory_endpoints():
    app, service = make(memory=Memory())
    with TestClient(service) as c:
        assert c.post("/v1/admin/memory/s", headers=H, json={"text": "likes tea"}).status_code == 201
        assert c.post("/v1/admin/memory/s", headers=H, json={"text": ""}).status_code == 422
        assert c.get("/v1/admin/memory/s?query=tea", headers=H).json()["results"] == ["likes tea"]
    app, service = make()
    with TestClient(service) as c:
        assert c.get("/v1/admin/memory/s", headers=H).status_code == 404


def _swarm_service(fn=basic):
    llm = Scripted(fn)
    app = hop.App({"r": hop.Agent("worker", llm=llm)})
    return create_service(app, admin_token="sekrit")


def _wait(c, rid, timeout=10):
    end = time.time() + timeout
    while time.time() < end:
        r = c.get(f"/v1/admin/swarms/{rid}", headers=H).json()
        if r["status"] != "running":
            return r
        time.sleep(0.05)
    raise AssertionError("swarm did not finish")


def test_swarm_run_lifecycle_and_events():
    with TestClient(_swarm_service()) as c:
        r = c.post("/v1/admin/swarms", headers=H, json={"goal": "find X", "budget": {"max_tokens": 100000}})
        assert r.status_code == 202
        rid = r.json()["id"]
        done = _wait(c, rid)
        assert done["status"] == "done" and done["outcome"]["answer"]
        assert [x["id"] for x in c.get("/v1/admin/swarms", headers=H).json()] == [rid]
        ev = c.get(f"/v1/admin/swarms/{rid}/events", headers=H)
        assert ev.headers["content-type"].startswith("text/event-stream")
        lines = [json.loads(l[6:]) for l in ev.text.splitlines() if l.startswith("data: ") and '"n"' in l]
        assert lines and "event: end" in ev.text


def test_swarm_validation_and_cancel():
    with TestClient(_swarm_service(lambda k, t: basic(k, t))) as c:
        assert c.post("/v1/admin/swarms", headers=H, json={"goal": "x", "roles": ["ghost"]}).status_code == 400
        assert c.post("/v1/admin/swarms", headers=H, json={"goal": ""}).status_code == 422
        assert c.get("/v1/admin/swarms/nope", headers=H).status_code == 404
        rid = c.post("/v1/admin/swarms", headers=H, json={"goal": "find X"}).json()["id"]
        c.post(f"/v1/admin/swarms/{rid}/cancel", headers=H)
        assert _wait(c, rid)["status"] in ("stopped", "done", "partial")
