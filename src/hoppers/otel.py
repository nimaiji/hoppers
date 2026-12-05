"""OpenTelemetry traces and metrics for Hoppers (``pip install "hoppers[otel]"``).

    app = hop.App(agents, observers=[hop.otel.OTelObserver()])

Hoppers only uses the OpenTelemetry API. Configure the SDK and exporter in
your program (or with the usual ``OTEL_*`` environment variables and
``opentelemetry-instrument``) and the data flows to your backend.

Each turn is a ``hoppers.turn`` span with a ``hoppers.llm`` or ``hoppers.tool``
child span per call. Attribute names follow the OpenTelemetry GenAI
conventions where one exists. Message text and tool arguments are never recorded.
"""

from __future__ import annotations

from typing import Any

from hoppers.observe import LLMCall, Observer, ToolCallInfo, TurnEnd, TurnError, TurnStart

try:
    from opentelemetry import metrics, trace
    from opentelemetry.trace import Status, StatusCode, set_span_in_context
except ImportError as e:  # pragma: no cover
    raise ImportError('hoppers.otel needs the otel extra: pip install "hoppers[otel]"') from e


def _ns(seconds: float) -> int:
    return int(seconds * 1_000_000_000)


class OTelObserver(Observer):
    def __init__(self, tracer_provider: Any = None, meter_provider: Any = None) -> None:
        from hoppers import __version__

        self._tracer = trace.get_tracer("hoppers", __version__, tracer_provider=tracer_provider)
        meter = metrics.get_meter("hoppers", __version__, meter_provider=meter_provider)
        self._turns = meter.create_counter("hoppers.turns", description="Finished turns")
        self._turn_time = meter.create_histogram("hoppers.turn.duration", unit="s")
        self._llm_time = meter.create_histogram("hoppers.llm.duration", unit="s")
        self._tool_time = meter.create_histogram("hoppers.tool.duration", unit="s")
        self._tokens = meter.create_counter("gen_ai.client.token.usage", unit="{token}")
        self._turn_spans: dict[str, Any] = {}

    def _child(self, name: str, turn_id: str, start: float, duration: float, attrs: dict[str, Any], ok: bool = True) -> None:
        parent = self._turn_spans.get(turn_id)
        ctx = set_span_in_context(parent) if parent is not None else None
        span = self._tracer.start_span(name, context=ctx, start_time=_ns(start), attributes=attrs)
        if not ok:
            span.set_status(Status(StatusCode.ERROR))
        span.end(end_time=_ns(start + duration))

    def on_turn_start(self, e: TurnStart) -> None:
        self._turn_spans[e.turn_id] = self._tracer.start_span(
            "hoppers.turn", start_time=_ns(e.started_at),
            attributes={"hoppers.session_id": e.session_id, "hoppers.role": e.role, "hoppers.turn_id": e.turn_id})

    def on_llm_call(self, e: LLMCall) -> None:
        attrs = {"gen_ai.request.model": e.model, "hoppers.role": e.role, "hoppers.step": e.step,
                 "hoppers.batch_size": e.batch_size, "hoppers.queue_wait": e.queue_wait}
        for key, val in (("gen_ai.usage.input_tokens", e.prompt_tokens),
                         ("gen_ai.usage.output_tokens", e.output_tokens),
                         ("hoppers.usage.cached_tokens", e.cached_tokens)):
            if val is not None:
                attrs[key] = val
        self._child("hoppers.llm", e.turn_id, e.started_at, e.duration, attrs)
        base = {"gen_ai.request.model": e.model, "hoppers.role": e.role}
        self._llm_time.record(e.duration, base)
        if e.prompt_tokens is not None:
            self._tokens.add(e.prompt_tokens, {**base, "gen_ai.token.type": "input"})
        if e.output_tokens is not None:
            self._tokens.add(e.output_tokens, {**base, "gen_ai.token.type": "output"})

    def on_tool_call(self, e: ToolCallInfo) -> None:
        self._child("hoppers.tool", e.turn_id, e.started_at, e.latency,
                    {"hoppers.tool": e.name, "hoppers.role": e.role, "hoppers.failed": e.failed}, ok=not e.failed)
        self._tool_time.record(e.latency, {"hoppers.tool": e.name, "hoppers.failed": e.failed})

    def on_turn_end(self, e: TurnEnd) -> None:
        span = self._turn_spans.pop(e.turn_id, None)
        if span is not None:
            span.set_attribute("hoppers.reason", e.reason)
            span.end(end_time=_ns(e.started_at + e.duration))
        self._turns.add(1, {"hoppers.role": e.role, "hoppers.status": "ok"})
        self._turn_time.record(e.duration, {"hoppers.role": e.role})

    def on_turn_error(self, e: TurnError) -> None:
        span = self._turn_spans.pop(e.turn_id, None)
        if span is not None:
            span.record_exception(e.error)
            span.set_status(Status(StatusCode.ERROR, str(e.error)))
            span.end(end_time=_ns(e.started_at + e.duration))
        self._turns.add(1, {"hoppers.role": e.role, "hoppers.status": "error"})
