import json
import logging

import pytest

import hoppers as hop
from hoppers.core.message import Message
from hoppers.llm import Reply, Usage
from hoppers.observe import LLMCall, ToolCallInfo, TurnEnd, TurnError, TurnStart
from tests.fakes import FakeChatModel, ai


@hop.tool
def ping(x: str) -> str:
    """Return x."""
    return x


@hop.tool
def boom(x: str) -> str:
    """Always fails."""
    raise RuntimeError("no")


def reply(text="done", calls=(), p=100, c=40, o=7):
    r = ai(text, calls)
    return Reply(message=r.message, usage=Usage(prompt_tokens=p, cached_tokens=c, output_tokens=o))


class Recorder(hop.Observer):
    def __init__(self):
        self.events = []

    def on_turn_start(self, e): self.events.append(e)
    def on_llm_call(self, e): self.events.append(e)
    def on_tool_call(self, e): self.events.append(e)
    def on_turn_end(self, e): self.events.append(e)
    def on_turn_error(self, e): self.events.append(e)


async def run(responses, observers, tools=(ping, boom)):
    llm = FakeChatModel(responses=responses)
    async with hop.App({"npc": hop.Agent("x", llm=llm)}, list(tools), observers=observers) as app:
        s = app.session("s1", role="npc", instruction="i")
        return await app.submit(s, "hi")


async def test_events_in_order_with_shared_turn_id():
    rec = Recorder()
    await run([reply("", [{"name": "ping", "args": {"x": "a"}}]), reply("done")], [rec])
    kinds = [type(e) for e in rec.events]
    assert kinds == [TurnStart, LLMCall, ToolCallInfo, LLMCall, TurnEnd]
    assert len({e.turn_id for e in rec.events}) == 1
    llm = rec.events[1]
    assert (llm.model, llm.step, llm.prompt_tokens, llm.cached_tokens, llm.output_tokens) == ("fake-model", 1, 100, 40, 7)
    assert rec.events[-1].reason == "no_tool_call" and rec.events[-1].record.output_tokens == 14


async def test_failed_tool_is_flagged():
    rec = Recorder()
    await run([reply("", [{"name": "boom", "args": {"x": "a"}}]), reply("ok")], [rec])
    assert [e.failed for e in rec.events if isinstance(e, ToolCallInfo)] == [True]


async def test_turn_error_event():
    rec = Recorder()
    with pytest.raises(Exception):
        await run([], [rec])  # the scripted model has no replies left
    assert isinstance(rec.events[-1], TurnError)


async def test_broken_observer_does_not_break_turn(caplog):
    class Bad(hop.Observer):
        def on_turn_end(self, e):
            raise ValueError("observer bug")

    rec = Recorder()
    with caplog.at_level(logging.ERROR, logger="hoppers"):
        result = await run([reply()], [Bad(), rec])
    assert result.response.content == "done"
    assert isinstance(rec.events[-1], TurnEnd)
    assert "observer bug" in caplog.text


async def test_cost_tracker():
    cost = hop.CostTracker({"fake-model": hop.Price(input=2.0, output=10.0, cached_input=0.5)})
    await run([reply("", [{"name": "ping", "args": {"x": "a"}}]), reply("done")], [cost])
    # per call: 60 fresh * 2 + 40 cached * 0.5 + 7 * 10 = 210 per million
    assert cost.total.calls == 2 and cost.total.prompt_tokens == 200 and cost.total.output_tokens == 14
    assert cost.total.cost == pytest.approx(2 * 210 / 1_000_000)
    assert cost.by_session["s1"].calls == 2 and cost.by_role["npc"].calls == 2
    assert not cost.unpriced


async def test_cost_tracker_flags_unpriced_models():
    cost = hop.CostTracker()
    await run([reply()], [cost])
    assert cost.unpriced == {"fake-model"} and cost.total.cost == 0 and cost.total.prompt_tokens == 100


async def test_logging_observer_json(caplog):
    lg = logging.getLogger("hoppers.test")
    with caplog.at_level(logging.DEBUG, logger="hoppers.test"):
        await run([reply()], [hop.LoggingObserver(lg)])
    ends = [r for r in caplog.records if getattr(r, "event", "") == "turn_end"]
    assert len(ends) == 1 and ends[0].session_id == "s1"
    line = json.loads(hop.JsonFormatter().format(ends[0]))
    assert line["event"] == "turn_end" and line["reason"] == "no_tool_call" and "hi" not in json.dumps(line)


def test_otel_spans_and_metrics():
    pytest.importorskip("opentelemetry.sdk")
    import asyncio

    from opentelemetry.sdk.metrics import MeterProvider
    from opentelemetry.sdk.metrics.export import InMemoryMetricReader
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    from hoppers.otel import OTelObserver

    exporter = InMemorySpanExporter()
    tp = TracerProvider()
    tp.add_span_processor(SimpleSpanProcessor(exporter))
    reader = InMemoryMetricReader()
    obs = OTelObserver(tracer_provider=tp, meter_provider=MeterProvider(metric_readers=[reader]))
    asyncio.run(run([reply("", [{"name": "ping", "args": {"x": "a"}}]), reply("done")], [obs]))

    spans = {s.name: s for s in exporter.get_finished_spans()}
    names = [s.name for s in exporter.get_finished_spans()]
    assert sorted(names) == ["hoppers.llm", "hoppers.llm", "hoppers.tool", "hoppers.turn"]
    turn = spans["hoppers.turn"]
    assert all(s.parent.span_id == turn.context.span_id for s in exporter.get_finished_spans() if s is not turn)
    assert turn.attributes["hoppers.session_id"] == "s1"
    assert "hi" not in str([s.attributes for s in exporter.get_finished_spans()])
    data = reader.get_metrics_data().resource_metrics[0].scope_metrics[0].metrics
    assert {m.name for m in data} >= {"hoppers.turns", "hoppers.llm.duration", "gen_ai.client.token.usage"}
