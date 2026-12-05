"""Spend budgets and a circuit breaker for model calls.

    app = hop.App(
        agents,
        budget=hop.Budget(max_cost=5.0, prices={"gpt-4o": hop.Price(2.5, 10)}),
        circuit_breaker=hop.CircuitBreaker(failure_threshold=5, reset_after=30),
    )

Both are checked right before each model call. A turn that is refused fails
with :class:`BudgetExceeded` or :class:`CircuitOpen`; other turns are not
affected. Calls already in flight finish, so a budget can be overshot by the
calls that were running when the limit was reached.
"""

from __future__ import annotations

import time
from typing import Callable, Mapping

from hoppers.observe import CostTracker, Price
from hoppers.providers._http import ProviderError


class BudgetExceeded(RuntimeError):
    """A token or cost limit was reached; the model call was not made."""


class CircuitOpen(RuntimeError):
    """The model connection is failing; the call was refused without being sent."""

    def __init__(self, model: str, retry_after: float) -> None:
        super().__init__(f"circuit open for {model!r}; retry in {retry_after:.0f}s")
        self.model = model
        self.retry_after = retry_after


class Budget:
    """Token and cost limits for the whole app and for each session.

    Parameters
    ----------
    max_tokens, max_cost:
        Limits across the app (prompt plus output tokens; cost in your
        currency).
    max_session_tokens, max_session_cost:
        The same limits for one session.
    prices:
        ``{model: Price}``. Cost limits only count models listed here, so give
        a price for every model when you set ``max_cost``; ``unpriced`` lists
        models that were used without one.
    """

    def __init__(
        self,
        *,
        max_tokens: int | None = None,
        max_cost: float | None = None,
        max_session_tokens: int | None = None,
        max_session_cost: float | None = None,
        prices: Mapping[str, Price] | None = None,
    ) -> None:
        self.max_tokens = max_tokens
        self.max_cost = max_cost
        self.max_session_tokens = max_session_tokens
        self.max_session_cost = max_session_cost
        self.spend = CostTracker(prices)

    @property
    def unpriced(self) -> set[str]:
        return self.spend.unpriced

    def check(self, session_id: str) -> None:
        total = self.spend.total
        used = total.prompt_tokens + total.output_tokens
        if self.max_tokens is not None and used >= self.max_tokens:
            raise BudgetExceeded(f"token budget reached ({used} of {self.max_tokens})")
        if self.max_cost is not None and total.cost >= self.max_cost:
            raise BudgetExceeded(f"cost budget reached ({total.cost:.4f} of {self.max_cost})")
        s = self.spend.by_session.get(session_id)
        if s is not None:
            if self.max_session_tokens is not None and s.prompt_tokens + s.output_tokens >= self.max_session_tokens:
                raise BudgetExceeded(f"session {session_id!r} reached its token budget")
            if self.max_session_cost is not None and s.cost >= self.max_session_cost:
                raise BudgetExceeded(f"session {session_id!r} reached its cost budget")

    def record(self, e) -> None:  # an LLMCall event
        self.spend.on_llm_call(e)


def counts_as_failure(exc: BaseException) -> bool:
    """Server trouble, timeouts and network errors trip the breaker.

    A 4xx answer other than 408 and 429 means the request itself was wrong,
    which retrying or tripping would not help.
    """
    if isinstance(exc, ProviderError):
        status = exc.status
        return status is None or status >= 500 or status in (408, 429)
    return not isinstance(exc, (BudgetExceeded, CircuitOpen))


class CircuitBreaker:
    """Stop calling a failing model connection for a while.

    After ``failure_threshold`` failures in a row the circuit opens and calls
    are refused with :class:`CircuitOpen`. After ``reset_after`` seconds one
    probe call is let through: success closes the circuit, failure reopens it.
    The App keeps one breaker state per model connection.
    """

    def __init__(
        self,
        failure_threshold: int = 5,
        reset_after: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if failure_threshold < 1 or reset_after <= 0:
            raise ValueError("failure_threshold must be >= 1 and reset_after > 0")
        self.failure_threshold = failure_threshold
        self.reset_after = reset_after
        self._clock = clock
        self.failures = 0
        self.opened_at: float | None = None
        self._probing = False

    def clone(self) -> "CircuitBreaker":
        return CircuitBreaker(self.failure_threshold, self.reset_after, self._clock)

    @property
    def state(self) -> str:
        if self.opened_at is None:
            return "closed"
        if self._probing or self._clock() - self.opened_at >= self.reset_after:
            return "half_open"
        return "open"

    def before_call(self, model: str = "") -> None:
        if self.opened_at is None:
            return
        elapsed = self._clock() - self.opened_at
        if elapsed < self.reset_after:
            raise CircuitOpen(model, self.reset_after - elapsed)
        if self._probing:
            raise CircuitOpen(model, self.reset_after)
        self._probing = True

    def success(self) -> None:
        self.failures = 0
        self.opened_at = None
        self._probing = False

    def failure(self, exc: BaseException) -> None:
        if not counts_as_failure(exc):
            self._probing = False
            return
        self.failures += 1
        if self._probing or self.failures >= self.failure_threshold:
            self.opened_at = self._clock()
        self._probing = False
