"""Output references, final tools and flows."""

from __future__ import annotations

import asyncio

import pytest

import hoppers as hop
from hoppers.toolchain import KeyValueStore
from tests.fakes import FakeChatModel, ai


# -- Refs ------------------------------------------------------------------


def test_refs_expand_nested_and_plain() -> None:
    refs = hop.Refs({"x": lambda n: n.upper()})
    assert refs.expand("a {{x:foo}} b {{ x : bar }}") == "a FOO b BAR"
    assert refs.expand({"k": ["{{x:z}}", 3], "n": 1}) == {"k": ["Z", 3], "n": 1}
    assert refs.expand("no refs {here}") == "no refs {here}"


def test_refs_errors_are_refs_errors() -> None:
    def bad(n: str) -> str:
        raise KeyError(n)

    refs = hop.Refs({"bad": bad})
    with pytest.raises(hop.RefError, match="unknown reference scheme"):
        refs.expand("{{nope:1}}")
    with pytest.raises(hop.RefError, match="cannot expand"):
        refs.expand("{{bad:1}}")


def test_kv_resolve_prefix_and_skip() -> None:
    kv = KeyValueStore()
    kv.set("s/0", "A")
    kv.set("s/1", "none")
    kv.set("s/2", "C")
    assert kv.resolve("s/*", skip=("", "none"), sep="\n\n") == "A\n\nC"
    assert kv.resolve("s/1") == "none"
    with pytest.raises(KeyError):
        kv.resolve("t/*")


async def test_registry_expands_before_tool_runs() -> None:
    kv = KeyValueStore()
    kv.set("a", "HELLO")
    seen: list[str] = []

    @hop.tool
    def write(text: str) -> str:
        """Write."""
        seen.append(text)
        return "ok"

    refs = hop.Refs({"kv": kv.resolve})
    reg = hop.ToolRegistry([write], refs=refs)
    r = await reg.run({"name": "write", "args": {"text": "x {{kv:a}} y"}}, None)  # type: ignore[arg-type]
    assert not r.failed and seen == ["x HELLO y"]
    r = await reg.run({"name": "write", "args": {"text": "{{kv:missing}}"}}, None)  # type: ignore[arg-type]
    assert r.failed and "missing" in r.content


# -- final tools ------------------------------------------------------------


def _save_tool(log: list[str]) -> hop.Tool:
    @hop.tool
    def save(v: str) -> str:
        """Save."""
        log.append(v)
        return f"saved {v}"

    return save


async def test_final_tool_skips_last_model_call() -> None:
    log: list[str] = []
    llm = FakeChatModel([ai("", [{"name": "save", "args": {"v": "1"}, "id": "c"}]), ai("done")])
    agent = hop.Agent("r", llm=llm, final_tools=["save"])
    async with hop.App({"r": agent}, [_save_tool(log)]) as app:
        res = await app.submit(app.session("s", role="r", instruction=""), "go")
    assert res.reason == "final_tool" and res.response.content == "saved 1"
    assert len(llm.calls) == 1 and log == ["1"]


async def test_final_tool_failure_keeps_going() -> None:
    llm = FakeChatModel([ai("", [{"name": "nope", "args": {}, "id": "c"}]), ai("recovered")])
    agent = hop.Agent("r", llm=llm, final_tools=["nope"])
    async with hop.App({"r": agent}, []) as app:
        res = await app.submit(app.session("s", role="r", instruction=""), "go")
    assert res.reason == "no_tool_call" and res.response.content == "recovered" and len(llm.calls) == 2


async def test_final_tool_with_refs_end_to_end() -> None:
    kv = KeyValueStore()
    kv.set("sec/0", "ONE")
    kv.set("sec/1", "TWO")
    out: list[str] = []

    @hop.tool
    def write_file(content: str) -> str:
        """Write."""
        out.append(content)
        return "written"

    llm = FakeChatModel([ai("", [{"name": "write_file", "args": {"content": "# T\n{{kv:sec/*}}"}, "id": "c"}])])
    agent = hop.Agent("w", llm=llm, final_tools=["write_file"])
    async with hop.App({"w": agent}, [write_file], refs=hop.Refs({"kv": kv.resolve})) as app:
        await app.submit(app.session("s", role="w", instruction=""), "go")
    assert out == ["# T\nONE\nTWO"] and len(llm.calls) == 1


# -- Flow ----------------------------------------------------------------------


async def test_flow_starts_branches_independently() -> None:
    order: list[str] = []

    def step(name: str, delay: float):
        async def run(deps):
            await asyncio.sleep(delay)
            order.append(name)
            return (name, sorted(deps))
        return run

    f = hop.Flow()
    f.add("a1", step("a1", 0.01))
    f.add("a2", step("a2", 0.15))
    f.add("b1", step("b1", 0.01), after=["a1"])  # starts when a1 is done, not when a2 is
    f.add("end", step("end", 0), after=["b1", "a2"])
    res = await f.run()
    assert order == ["a1", "b1", "a2", "end"]
    assert res["end"] == ("end", ["a2", "b1"])


async def test_flow_skips_and_strict_false() -> None:
    async def boom(_):
        raise RuntimeError("x")

    async def ok(deps):
        return "ran"

    f = hop.Flow()
    f.add("a", boom)
    f.add("b", ok, after=["a"])
    f.add("c", ok, after=["a"], strict=False)
    res = await f.run()
    assert isinstance(res["a"], RuntimeError) and isinstance(res["b"], hop.Skipped) and res["c"] == "ran"


async def test_flow_rejects_cycles_and_unknown() -> None:
    f = hop.Flow()
    f.add("a", lambda d: None, after=["b"])
    f.add("b", lambda d: None, after=["a"])
    with pytest.raises(ValueError, match="cycle"):
        await f.run()
    g = hop.Flow()
    g.add("a", lambda d: None, after=["zzz"])
    with pytest.raises(ValueError, match="unknown"):
        await g.run()


async def test_flow_turn_uses_app_submit() -> None:
    llm = FakeChatModel([ai("first"), ai("second")])
    agent = hop.Agent("r", llm=llm)
    async with hop.App({"r": agent}) as app:
        f = hop.Flow()
        f.turn("one", app, app.session("one", role="r", instruction=""), "go")
        f.turn("two", app, lambda r: app.session("two", role="r", instruction=""),
               lambda r: "after " + r["one"].response.content, after=["one"])
        res = await f.run()
    assert res["one"].response.content == "first" and res["two"].response.content == "second"
    assert "after first" in str(llm.calls[1])
