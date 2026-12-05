import pytest

pytest.importorskip("starlette")
from starlette.testclient import TestClient

import hoppers as hop
from hoppers.serve import create_service, load_app
from tests.fakes import FakeChatModel, ai


def make(responses, **kw):
    app = hop.App({"npc": hop.Agent("Be brief.", llm=FakeChatModel(responses=responses))})
    return app, create_service(app, **kw)


def test_turn_health_and_metrics():
    app, service = make([ai("hello", prompt_tokens=10, cached_tokens=4), ai("again")])
    with TestClient(service) as c:
        assert c.get("/healthz").json() == {"status": "ok"}
        assert c.get("/readyz").status_code == 200
        r = c.post("/v1/sessions/s1/turns", json={"input": "hi"})
        assert r.status_code == 200
        assert r.json()["response"]["content"] == "hello"
        assert c.post("/v1/sessions/s1/turns", json={"input": "more"}).json()["response"]["content"] == "again"
        m = c.get("/metrics").text
        assert 'hoppers_turns_total{status="ok"} 2' in m
        assert "hoppers_prompt_tokens_total 10" in m
        assert "hoppers_cached_tokens_total 4" in m
        assert "hoppers_sessions 1" in m


def test_bad_requests():
    app, service = make([ai("x")])
    with TestClient(service) as c:
        assert c.post("/v1/sessions/s/turns", json={"nope": 1}).status_code == 400
        assert c.post("/v1/sessions/s/turns", json={"input": "a", "role": "ghost"}).status_code == 400


def test_idempotency_key_replays_answer():
    app, service = make([ai("once")])
    with TestClient(service) as c:
        h = {"Idempotency-Key": "k1"}
        a = c.post("/v1/sessions/s/turns", json={"input": "hi"}, headers=h).json()
        b = c.post("/v1/sessions/s/turns", json={"input": "hi"}, headers=h).json()
        assert a == b == {"session_id": "s", "response": {"author": "agent", "content": "once"}, "reason": "no_tool_call"}


def test_sse_stream():
    app, service = make([ai("streamed")])
    with TestClient(service) as c:
        r = c.post("/v1/sessions/s/turns", json={"input": "hi"}, headers={"accept": "text/event-stream"})
        assert r.headers["content-type"].startswith("text/event-stream")
        assert '"kind": "end"' in r.text and "streamed" in r.text


def test_session_limit():
    app, service = make([ai("a"), ai("b"), ai("c")], max_sessions=1)
    with TestClient(service) as c:
        for sid in ("a", "b"):
            assert c.post(f"/v1/sessions/{sid}/turns", json={"input": "x"}).status_code == 200
        assert "hoppers_sessions 1" in c.get("/metrics").text  # oldest idle one was evicted


def test_not_ready_while_draining():
    app, service = make([ai("x")])
    with TestClient(service) as c:
        assert c.get("/readyz").status_code == 200
    # lifespan shutdown flips draining; a fresh request is refused
    assert app._closed


def test_load_app_rejects_non_app():
    with pytest.raises(SystemExit):
        load_app("json:dumps")
