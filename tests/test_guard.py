import pytest

import hoppers as hop
from hoppers.llm import Reply, Usage
from hoppers.providers._http import ProviderError
from tests.fakes import FakeChatModel, ai


def reply(text="ok", p=100, o=50):
    r = ai(text)
    return Reply(message=r.message, usage=Usage(prompt_tokens=p, output_tokens=o))


class FlakyModel(FakeChatModel):
    """Raises the scripted errors in order, then answers."""

    def __init__(self, errors, **kw):
        super().__init__(responses=[reply()] * 20, **kw)
        self.errors = list(errors)
        self.attempts = 0

    async def stream(self, prompt, tools=()):
        self.attempts += 1
        if self.errors:
            raise self.errors.pop(0)
        async for c in super().stream(prompt, tools):
            yield c


def make(llm, **kw):
    return hop.App({"npc": hop.Agent("x", llm=llm)}, **kw)


async def turn(app, sid="s1"):
    return await app.submit(app.session(sid, role="npc", instruction="i"), "hi")


async def test_token_budget_refuses_next_call_only():
    app = make(FakeChatModel(responses=[reply()] * 5), budget=hop.Budget(max_tokens=200))
    async with app:
        await turn(app, "a")  # 150 tokens: under the limit
        await turn(app, "b")  # starts at 150, ends at 300
        with pytest.raises(hop.BudgetExceeded):
            await turn(app, "c")
        assert app.budget.spend.total.calls == 2


async def test_cost_and_session_budgets():
    prices = {"fake-model": hop.Price(input=1000.0, output=1000.0)}  # 0.15 per 150-token call
    app = make(FakeChatModel(responses=[reply()] * 5),
               budget=hop.Budget(max_session_cost=0.1, prices=prices))
    async with app:
        s = app.session("a", role="npc", instruction="i")
        await app.submit(s, "one")
        with pytest.raises(hop.BudgetExceeded, match="session 'a'"):
            await app.submit(s, "two")
        await turn(app, "other")  # another session is unaffected


async def test_breaker_opens_then_recovers():
    now = [0.0]
    breaker = hop.CircuitBreaker(failure_threshold=2, reset_after=10, clock=lambda: now[0])
    boom = ProviderError("fake", 503, "down")
    llm = FlakyModel([boom, boom])
    app = make(llm, circuit_breaker=breaker)
    async with app:
        for sid in ("a", "b"):
            with pytest.raises(ProviderError):
                await turn(app, sid)
        with pytest.raises(hop.CircuitOpen) as info:
            await turn(app, "c")
        assert llm.attempts == 2 and info.value.retry_after == pytest.approx(10)
        now[0] = 11.0  # reset window passed: one probe call goes through
        assert (await turn(app, "d")).response.content == "ok"
        assert (await turn(app, "e")).response.content == "ok"
        assert llm.attempts == 4


async def test_client_errors_do_not_trip_the_breaker():
    bad = ProviderError("fake", 400, "bad request")
    llm = FlakyModel([bad, bad, bad])
    app = make(llm, circuit_breaker=hop.CircuitBreaker(failure_threshold=2))
    async with app:
        for sid in "abc":
            with pytest.raises(ProviderError):
                await turn(app, sid)
        assert (await turn(app, "d")).response.content == "ok"


def test_breaker_validation_and_states():
    now = [0.0]
    b = hop.CircuitBreaker(1, 5, clock=lambda: now[0])
    assert b.state == "closed"
    b.failure(RuntimeError("x"))
    assert b.state == "open"
    now[0] = 6
    assert b.state == "half_open"
    b.before_call("m")
    with pytest.raises(hop.CircuitOpen):
        b.before_call("m")  # only one probe at a time
    b.success()
    assert b.state == "closed"
    with pytest.raises(ValueError):
        hop.CircuitBreaker(0)


def test_serve_maps_guard_errors():
    pytest.importorskip("starlette")
    from starlette.testclient import TestClient

    from hoppers.serve import create_service

    app = make(FakeChatModel(responses=[reply()] * 3), budget=hop.Budget(max_tokens=100))
    with TestClient(create_service(app)) as c:
        assert c.post("/v1/sessions/a/turns", json={"input": "x"}).status_code == 200
        r = c.post("/v1/sessions/b/turns", json={"input": "x"})
        assert r.status_code == 429 and r.json()["kind"] == "budget_exceeded"
