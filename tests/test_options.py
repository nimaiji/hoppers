"""Tests for the configurable speed options: rate limits, cache keys,
Anthropic history caching, profiles, the ready hook and the response cache."""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any, Sequence

import httpx
import pytest

import hoppers as hop
from hoppers.cache import CachedChatModel
from hoppers.core.agent import Agent
from hoppers.core.app import PROFILES, App
from hoppers.core.message import Message, Prompt
from hoppers.core.session import Session
from hoppers.llm import ChatModel, Reply, calling, current_call
from hoppers.providers._http import TokenBucket
from hoppers.providers.anthropic import AnthropicChat
from hoppers.providers.openai import OpenAIChat


def _mock(model: Any, handler: Any) -> list[httpx.Request]:
    seen: list[httpx.Request] = []

    async def wrapped(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        out = handler(request)
        return await out if asyncio.iscoroutine(out) else out

    http = model._http
    http._client = httpx.AsyncClient(
        base_url=http.base_url, headers=http.headers, transport=httpx.MockTransport(wrapped)
    )
    http._loop = asyncio.get_running_loop()
    return seen


def _ok(text: str = "ok") -> httpx.Response:
    return httpx.Response(200, json={"choices": [{"message": {"content": text}}]})


# ---------------------------------------------------------------------------
# Token buckets
# ---------------------------------------------------------------------------


async def test_token_bucket_spaces_requests() -> None:
    bucket = TokenBucket(per_minute=600)  # 10 per second, burst of 600
    bucket._level = 0  # start empty
    t0 = time.monotonic()
    for _ in range(3):
        await bucket.take(1)
    assert time.monotonic() - t0 >= 0.25


async def test_requests_per_minute_limits_the_connection() -> None:
    llm = OpenAIChat("m", api_key="k", requests_per_minute=600)
    llm._http.requests._level = 1  # one request available right now
    _mock(llm, lambda r: _ok())
    t0 = time.monotonic()
    await asyncio.gather(*[llm.complete("x") for _ in range(3)])
    # The 2nd and 3rd each wait about 0.1 s for the bucket.
    assert time.monotonic() - t0 >= 0.18


async def test_tokens_per_minute_counts_request_size() -> None:
    llm = OpenAIChat("m", api_key="k", tokens_per_minute=60_000)
    bucket = llm._http.tokens
    _mock(llm, lambda r: _ok())
    before = bucket._level
    await llm.complete("x" * 4000)
    assert before - bucket._level >= 1000


def test_no_buckets_by_default() -> None:
    llm = OpenAIChat("m", api_key="k")
    assert llm._http.requests is None and llm._http.tokens is None


# ---------------------------------------------------------------------------
# Cache key and affinity header
# ---------------------------------------------------------------------------


async def test_session_cache_key_and_affinity_header_are_sent() -> None:
    llm = OpenAIChat("m", api_key="k", cache_key="session", affinity_header="x-session-id")
    seen = _mock(llm, lambda r: _ok())
    with calling("npc-7", "guard"):
        await llm.complete("x")
    body = json.loads(seen[0].content)
    assert body["prompt_cache_key"] == "guard:npc-7"
    assert seen[0].headers["x-session-id"] == "guard:npc-7"


async def test_role_cache_key() -> None:
    llm = OpenAIChat("m", api_key="k", cache_key="role")
    seen = _mock(llm, lambda r: _ok())
    with calling("npc-7", "guard"):
        await llm.complete("x")
    assert json.loads(seen[0].content)["prompt_cache_key"] == "guard"


async def test_no_cache_key_by_default() -> None:
    llm = OpenAIChat("m", api_key="k")
    seen = _mock(llm, lambda r: _ok())
    with calling("npc-7", "guard"):
        await llm.complete("x")
    assert "prompt_cache_key" not in json.loads(seen[0].content)
    assert "x-session-id" not in seen[0].headers


def test_bad_cache_key_rejected() -> None:
    with pytest.raises(ValueError):
        OpenAIChat("m", api_key="k", cache_key="everything")  # type: ignore[arg-type]


async def test_app_sets_call_context_for_each_call() -> None:
    seen: list[Any] = []

    class Spy(ChatModel):
        provider = "spy"

        async def complete(self, prompt: Any, tools: Sequence[Any] = ()) -> Reply:
            seen.append(current_call())
            return Reply.text("ok")

    async with App({"guard": Agent("g", llm=Spy("m"))}) as app:
        await app.submit(app.session("npc-1", role="guard", instruction="."), "hi")
    assert seen[0].session_id == "npc-1" and seen[0].role == "guard"
    assert current_call() is None


# ---------------------------------------------------------------------------
# Anthropic rolling cache breakpoint
# ---------------------------------------------------------------------------


def _anthropic_ok() -> httpx.Response:
    return httpx.Response(
        200, json={"content": [{"type": "text", "text": "ok"}], "usage": {"input_tokens": 1}}
    )


async def test_anthropic_cache_history_marks_last_block() -> None:
    llm = AnthropicChat("claude-x", api_key="ak", cache_prompt=True, cache_history=True)
    seen = _mock(llm, lambda r: _anthropic_ok())
    history = [
        Message(author="user", content="a"),
        Message(author="agent", content="b"),
        Message(author="user", content="c"),
    ]
    await llm.complete(Prompt(system=["sys"], messages=history))
    body = json.loads(seen[0].content)
    assert body["system"][-1]["cache_control"] == {"type": "ephemeral"}
    assert body["messages"][-1]["content"][-1]["cache_control"] == {"type": "ephemeral"}
    # Earlier messages carry no breakpoint.
    assert "cache_control" not in body["messages"][0]["content"][-1]


async def test_anthropic_no_history_breakpoint_by_default() -> None:
    llm = AnthropicChat("claude-x", api_key="ak")
    seen = _mock(llm, lambda r: _anthropic_ok())
    await llm.complete("hello")
    body = json.loads(seen[0].content)
    assert "cache_control" not in json.dumps(body)


# ---------------------------------------------------------------------------
# Profiles
# ---------------------------------------------------------------------------


class Echo(ChatModel):
    provider = "echo"

    async def complete(self, prompt: Any, tools: Sequence[Any] = ()) -> Reply:
        return Reply.text("ok")


def test_profiles_fill_defaults_and_explicit_values_win() -> None:
    inter = App({"r": Agent("r", llm=Echo("m"))})
    assert inter.profile == "interactive"
    assert inter._batch_size == PROFILES["interactive"]["batch_size"]
    bulk = App({"r": Agent("r", llm=Echo("m"))}, profile="bulk")
    assert bulk._concurrency == PROFILES["bulk"]["concurrency"]
    assert bulk._batch_size == PROFILES["bulk"]["batch_size"]
    mixed = App({"r": Agent("r", llm=Echo("m"))}, profile="bulk", concurrency=3)
    assert mixed._concurrency == 3
    with pytest.raises(ValueError):
        App({"r": Agent("r", llm=Echo("m"))}, profile="fast")  # type: ignore[arg-type]


async def test_bulk_profile_runs() -> None:
    async with App({"r": Agent("r", llm=Echo("m"))}, profile="bulk") as app:
        out = await asyncio.gather(
            *[app.submit(app.session(f"s{i}", role="r", instruction="."), "go") for i in range(50)]
        )
    assert all(r.response.content == "ok" for r in out)


# ---------------------------------------------------------------------------
# ready() hook: out-of-order scheduling
# ---------------------------------------------------------------------------


async def test_unready_session_is_parked_and_others_run() -> None:
    order: list[str] = []
    blocked = {"b"}

    class Rec(ChatModel):
        provider = "rec"

        async def complete(self, prompt: Any, tools: Sequence[Any] = ()) -> Reply:
            order.append(prompt.messages[-1].content)
            return Reply.text("ok")

    async with App(
        {"r": Agent("r", llm=Rec("m"))}, ready=lambda s: s.id not in blocked, concurrency=1
    ) as app:
        a = app.session("a", role="r", instruction=".")
        b = app.session("b", role="r", instruction=".")
        c = app.session("c", role="r", instruction=".")
        tb = asyncio.create_task(app.submit(b, "b"))
        await asyncio.sleep(0.01)
        await asyncio.gather(app.submit(a, "a"), app.submit(c, "c"))
        assert app.parked == ["b"]
        assert not tb.done()
        blocked.clear()
        assert await app.recheck() == 1
        await tb
    assert order == ["a", "c", "b"]


async def test_parked_sessions_are_rechecked_when_a_turn_ends() -> None:
    done: set[str] = set()

    # "late" may only start after "early" has finished its turn.
    def ready(s: Session) -> bool:
        return s.id != "late" or "early" in done

    class Slow(ChatModel):
        provider = "slow"

        async def complete(self, prompt: Any, tools: Sequence[Any] = ()) -> Reply:
            await asyncio.sleep(0.02)
            return Reply.text("ok")

    async with App({"r": Agent("r", llm=Slow("m"))}, ready=ready) as app:
        early = app.session("early", role="r", instruction=".")
        late = app.session("late", role="r", instruction=".")

        async def run_early() -> None:
            await app.submit(early, "go")

        t_late = asyncio.create_task(app.submit(late, "go"))
        await asyncio.sleep(0.005)
        assert app.parked == ["late"]
        # Mark progress before the end-of-turn recheck runs.
        orig = app._end_turn

        async def end_turn(session: Session, *a: Any, **k: Any) -> None:
            done.add(session.id)
            await orig(session, *a, **k)

        app._end_turn = end_turn  # type: ignore[method-assign]
        await run_early()
        await asyncio.wait_for(t_late, 1.0)
    assert app.parked == []


async def test_aclose_fails_parked_turns() -> None:
    app = App({"r": Agent("r", llm=Echo("m"))}, ready=lambda s: False)
    s = app.session("x", role="r", instruction=".")
    task = asyncio.create_task(app.submit(s, "go"))
    await asyncio.sleep(0.01)
    await app.aclose()
    with pytest.raises(RuntimeError):
        await task


# ---------------------------------------------------------------------------
# Response cache
# ---------------------------------------------------------------------------


class Counting(ChatModel):
    provider = "count"

    def __init__(self) -> None:
        super().__init__("m", temperature=0)
        self.calls = 0

    async def complete(self, prompt: Any, tools: Sequence[Any] = ()) -> Reply:
        self.calls += 1
        await asyncio.sleep(0.01)
        return Reply.text(f"answer to {Prompt.of(prompt).messages[-1].content}")


async def test_cache_reuses_replies_and_shares_in_flight_calls() -> None:
    inner = Counting()
    llm = CachedChatModel(inner)
    a, b = await asyncio.gather(llm.complete("q"), llm.complete("q"))
    c = await llm.complete("q")
    assert inner.calls == 1
    assert a.content == b.content == c.content == "answer to q"
    assert a.message is not c.message
    await llm.complete("other")
    assert inner.calls == 2
    assert llm.hits == 2 and llm.misses == 2


async def test_cache_ignores_timestamps_but_not_content() -> None:
    inner = Counting()
    llm = CachedChatModel(inner)
    await llm.complete([Message(author="user", content="q")])
    await asyncio.sleep(0.001)
    await llm.complete([Message(author="user", content="q")])
    await llm.complete([Message(author="user", content="q2")])
    assert inner.calls == 2


async def test_cache_lru_limit() -> None:
    inner = Counting()
    llm = CachedChatModel(inner, maxsize=2)
    for q in ("a", "b", "c", "a"):
        await llm.complete(q)
    assert inner.calls == 4


async def test_cache_stream_and_app() -> None:
    inner = Counting()
    llm = CachedChatModel(inner)
    async with App({"r": Agent("r", llm=llm)}) as app:
        for i in range(3):
            s = app.session(f"s{i}", role="r", instruction="same")
            r = await app.submit(s, "same question")
            assert r.response.content == "answer to same question"
    assert inner.calls == 1


async def test_failed_call_is_not_cached() -> None:
    class Flaky(Counting):
        async def complete(self, prompt: Any, tools: Sequence[Any] = ()) -> Reply:
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("boom")
            return Reply.text("ok")

    llm = CachedChatModel(Flaky())
    with pytest.raises(RuntimeError):
        await llm.complete("q")
    assert (await llm.complete("q")).content == "ok"
