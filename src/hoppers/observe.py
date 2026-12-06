"""Observers: watch turns, model calls and tool calls without touching the runtime.

    app = hop.App(agents, observers=[hop.LoggingObserver(), hop.CostTracker(prices)])

An observer is any object with some of the ``on_*`` methods below (subclass
:class:`Observer` and override what you need). Calls are synchronous and
should be quick. An observer that raises is logged and skipped: it can never
break a turn.
"""

from __future__ import annotations

import json
import logging
from collections import defaultdict
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Mapping

if TYPE_CHECKING:
    from hoppers.core.measure import TurnRecord

log = logging.getLogger("hoppers")


@dataclass(frozen=True)
class TurnStart:
    turn_id: str
    session_id: str
    role: str
    started_at: float  # wall clock, seconds since the epoch


@dataclass(frozen=True)
class LLMCall:
    turn_id: str
    session_id: str
    role: str
    model: str
    step: int
    started_at: float
    duration: float
    time_to_first_output: float
    queue_wait: float
    batch_size: int
    prompt_tokens: int | None
    cached_tokens: int | None
    output_tokens: int | None


@dataclass(frozen=True)
class ToolCallInfo:
    turn_id: str
    session_id: str
    role: str
    name: str
    started_at: float
    latency: float
    queue_wait: float
    failed: bool
    args: dict | None = None  # the arguments the model passed


@dataclass(frozen=True)
class TurnEnd:
    turn_id: str
    session_id: str
    role: str
    reason: str
    started_at: float
    duration: float
    record: "TurnRecord"


@dataclass(frozen=True)
class TurnError:
    turn_id: str
    session_id: str
    role: str
    started_at: float
    duration: float
    error: BaseException


class Observer:
    """Base class: every hook does nothing."""

    def on_turn_start(self, e: TurnStart) -> None: ...
    def on_llm_call(self, e: LLMCall) -> None: ...
    def on_tool_call(self, e: ToolCallInfo) -> None: ...
    def on_turn_end(self, e: TurnEnd) -> None: ...
    def on_turn_error(self, e: TurnError) -> None: ...


def notify(observers: list[Any], hook: str, event: Any) -> None:
    for obs in observers:
        fn = getattr(obs, hook, None)
        if fn is None:
            continue
        try:
            fn(event)
        except Exception:  # noqa: BLE001 - an observer must never break a turn
            log.exception("observer %r failed in %s", obs, hook)


# ---------------------------------------------------------------------------
# Structured logging
# ---------------------------------------------------------------------------


class JsonFormatter(logging.Formatter):
    """One JSON object per log line, including any ``extra`` fields."""

    _skip = set(logging.makeLogRecord({}).__dict__) | {"message", "asctime"}

    def format(self, record: logging.LogRecord) -> str:
        data = {"time": self.formatTime(record, "%Y-%m-%dT%H:%M:%S%z"), "level": record.levelname,
                "logger": record.name, "message": record.getMessage()}
        data.update({k: v for k, v in record.__dict__.items() if k not in self._skip})
        if record.exc_info:
            data["exception"] = self.formatException(record.exc_info)
        return json.dumps(data, default=str)


class LoggingObserver(Observer):
    """Log every turn, model call and tool call with ids and timings.

    Turn and error lines are INFO and ERROR; model and tool calls are DEBUG.
    Message text and tool arguments are never logged.
    """

    def __init__(self, logger: logging.Logger | None = None) -> None:
        self.log = logger or logging.getLogger("hoppers")

    def on_turn_start(self, e: TurnStart) -> None:
        self.log.debug("turn start", extra={"event": "turn_start", "turn_id": e.turn_id, "session_id": e.session_id, "role": e.role})

    def on_llm_call(self, e: LLMCall) -> None:
        self.log.debug("llm call", extra={
            "event": "llm_call", "turn_id": e.turn_id, "session_id": e.session_id, "role": e.role,
            "model": e.model, "step": e.step, "duration": round(e.duration, 4),
            "queue_wait": round(e.queue_wait, 4), "prompt_tokens": e.prompt_tokens,
            "cached_tokens": e.cached_tokens, "output_tokens": e.output_tokens})

    def on_tool_call(self, e: ToolCallInfo) -> None:
        self.log.debug("tool call", extra={
            "event": "tool_call", "turn_id": e.turn_id, "session_id": e.session_id, "role": e.role,
            "tool": e.name, "latency": round(e.latency, 4), "failed": e.failed})

    def on_turn_end(self, e: TurnEnd) -> None:
        self.log.info("turn end", extra={
            "event": "turn_end", "turn_id": e.turn_id, "session_id": e.session_id, "role": e.role,
            "reason": e.reason, "duration": round(e.duration, 4),
            "llm_steps": len(e.record.llm_steps), "tool_runs": len(e.record.tool_runs)})

    def on_turn_error(self, e: TurnError) -> None:
        self.log.error("turn failed", extra={
            "event": "turn_error", "turn_id": e.turn_id, "session_id": e.session_id, "role": e.role,
            "duration": round(e.duration, 4), "error": f"{type(e.error).__name__}: {e.error}"})


# ---------------------------------------------------------------------------
# Token and cost accounting
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Price:
    """Price per one million tokens, in your currency.

    ``cached_input`` is what a cache-read token costs; when ``None`` cached
    tokens are charged at the full ``input`` price.
    """

    input: float
    output: float
    cached_input: float | None = None


@dataclass
class Spend:
    calls: int = 0
    prompt_tokens: int = 0
    cached_tokens: int = 0
    output_tokens: int = 0
    cost: float = 0.0


class CostTracker(Observer):
    """Sum tokens and cost per model, role and session.

    ``prices`` maps a model name to a :class:`Price`. A model with no entry
    still has its tokens counted and is listed in ``unpriced``. Hoppers ships
    no price list because prices change; copy them from your provider's page.
    """

    def __init__(self, prices: Mapping[str, Price] | None = None) -> None:
        self.prices = dict(prices or {})
        self.total = Spend()
        self.by_model: dict[str, Spend] = defaultdict(Spend)
        self.by_role: dict[str, Spend] = defaultdict(Spend)
        self.by_session: dict[str, Spend] = defaultdict(Spend)
        self.unpriced: set[str] = set()

    def cost_of(self, model: str, prompt: int, cached: int, output: int) -> float:
        price = self.prices.get(model)
        if price is None:
            self.unpriced.add(model)
            return 0.0
        cached_price = price.input if price.cached_input is None else price.cached_input
        fresh = max(prompt - cached, 0)
        return (fresh * price.input + cached * cached_price + output * price.output) / 1_000_000

    def on_llm_call(self, e: LLMCall) -> None:
        prompt, cached, output = e.prompt_tokens or 0, e.cached_tokens or 0, e.output_tokens or 0
        cost = self.cost_of(e.model, prompt, cached, output)
        for spend in (self.total, self.by_model[e.model], self.by_role[e.role], self.by_session[e.session_id]):
            spend.calls += 1
            spend.prompt_tokens += prompt
            spend.cached_tokens += cached
            spend.output_tokens += output
            spend.cost += cost
