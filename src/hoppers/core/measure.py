"""Measurement: records per-turn latency, token counts, and queue wait times."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from hoppers.llm import Reply


# ---------------------------------------------------------------------------
# Per-step records
# ---------------------------------------------------------------------------


@dataclass
class LLMStep:
    """Timing and token data for one agent (LLM) invocation.

    Attributes
    ----------
    queue_wait:
        Seconds the session spent waiting in the agent queue before the
        agent took it.
    time_to_first_output:
        Seconds from the LLM call starting to the first streamed chunk
        (or the full call duration when the model does not stream).
    duration:
        Total seconds from the LLM call starting to the last chunk.
    prompt_tokens:
        Input token count from the model's usage metadata, or ``None``
        when the provider does not include it.
    cached_tokens:
        Cache-read token count from the model's usage metadata, or
        ``None`` when not available.
    batch_size:
        How many sessions shared the LLM call that produced this step.
        ``1`` when the session was sent on its own.
    """

    queue_wait: float
    time_to_first_output: float
    duration: float
    prompt_tokens: int | None = None
    cached_tokens: int | None = None
    batch_size: int = 1
    output_tokens: int | None = None


@dataclass
class ToolRun:
    """Timing for one tool invocation.

    Attributes
    ----------
    name:
        The tool name.
    queue_wait:
        Seconds the session spent in the tool queue before being taken.
    latency:
        Seconds inside :meth:`~hoppers.tools.ToolRegistry.run`, including
        failures and timeouts.
    failed:
        ``True`` when the tool raised, timed out, or was not found.
    """

    name: str
    queue_wait: float
    latency: float
    failed: bool = False


# ---------------------------------------------------------------------------
# Per-turn aggregate
# ---------------------------------------------------------------------------


@dataclass
class TurnRecord:
    """Aggregate measurements for one complete turn.

    A turn starts when the session is submitted and ends when the
    response that has no tool call (or the step limit) is produced.

    Attributes
    ----------
    llm_steps:
        One :class:`LLMStep` for each time the agent called the LLM.
    tool_runs:
        One :class:`ToolRun` for each tool that was called.
    time_to_decision:
        Seconds from the agent first taking the session at the start of
        the turn to the response that ends the turn.  ``None`` when the
        turn has not completed yet.
    role_changes:
        How many role changes happened during this turn.
    history_len_at_start:
        Length of ``session.history`` at the start of the turn.  Used
        to measure the cost of moving sessions by value as context grows.
    """

    llm_steps: list[LLMStep] = field(default_factory=list)
    tool_runs: list[ToolRun] = field(default_factory=list)
    time_to_decision: float | None = None
    role_changes: int = 0
    history_len_at_start: int = 0

    # ------------------------------------------------------------------
    # Derived properties
    # ------------------------------------------------------------------

    @property
    def prompt_tokens(self) -> int | None:
        """Sum of prompt tokens across all LLM steps, or ``None`` if any
        step is missing usage data."""
        vals = [s.prompt_tokens for s in self.llm_steps]
        if any(v is None for v in vals):
            return None
        return sum(v for v in vals if v is not None)  # type: ignore[misc]

    @property
    def cached_tokens(self) -> int | None:
        """Sum of cached tokens across all LLM steps, or ``None`` if any
        step is missing usage data."""
        vals = [s.cached_tokens for s in self.llm_steps]
        if any(v is None for v in vals):
            return None
        return sum(v for v in vals if v is not None)  # type: ignore[misc]

    @property
    def output_tokens(self) -> int | None:
        """Sum of generated tokens across all LLM steps, or ``None`` if any
        step is missing usage data."""
        vals = [s.output_tokens for s in self.llm_steps]
        if any(v is None for v in vals):
            return None
        return sum(v for v in vals if v is not None)  # type: ignore[misc]

    @property
    def queue_wait(self) -> float:
        """Total queue wait (agent + tool queues) for the turn."""
        return sum(s.queue_wait for s in self.llm_steps) + sum(
            r.queue_wait for r in self.tool_runs
        )


# ---------------------------------------------------------------------------
# Token extraction helper
# ---------------------------------------------------------------------------


def extract_tokens(response: Reply) -> tuple[int | None, int | None]:
    """Return ``(prompt_tokens, cached_tokens)`` from a model :class:`Reply`.

    Either value is ``None`` when the provider did not report it.
    """
    usage = getattr(response, "usage", None)
    if usage is None:
        return None, None
    return usage.prompt_tokens, usage.cached_tokens


# ---------------------------------------------------------------------------
# Baseline and reserved-measurement enumerations
# ---------------------------------------------------------------------------


class Baseline(Enum):
    """Named baselines for the measurement harness.

    These are reference configurations that a later harness will run the
    same session loop against to produce comparable numbers.

    Members
    -------
    PREFIX_CACHE_OFF:
        One inference engine with prefix caching disabled.
    PREFIX_CACHE_ON_FULL_HISTORY:
        One engine with prefix caching on; every prompt includes the full
        message history.
    ROUND_ROBIN_WORKERS:
        Several identical workers behind a round-robin dispatcher.
    CACHE_AWARE_ROUTER:
        Several identical workers behind a cache-aware router (e.g. llm-d,
        vLLM production stack, or SGLang).
    """

    PREFIX_CACHE_OFF = "prefix_cache_off"
    PREFIX_CACHE_ON_FULL_HISTORY = "prefix_cache_on_full_history"
    ROUND_ROBIN_WORKERS = "round_robin_workers"
    CACHE_AWARE_ROUTER = "cache_aware_router"


class Measurement(Enum):
    """Named measurements reserved for the harness.

    Members
    -------
    SESSION_MOVE_BY_VALUE:
        Cost of moving sessions by value as context grows (research case).
    ROLE_CHANGE:
        Cost of a role change (cache miss on the new agent's instructions).
    """

    SESSION_MOVE_BY_VALUE = "session_move_by_value"
    ROLE_CHANGE = "role_change"
