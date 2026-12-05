"""Dataflow: start each step as soon as the steps it needs are done.

A phase barrier ("all researchers finish, then all critics start") makes
every stage wait for its slowest member.  A flow declares only what each
step needs, so a critic starts when its own researcher is done and an editor
when its own critics are done, while other branches are still running.

    flow = hop.Flow()
    for r in range(40):
        flow.turn(f"research-{r}", app, app.session(...), "Find papers.")
        flow.turn(f"check-{r}", app, app.session(...), "Check the note.", after=[f"research-{r}"])
    flow.turn("write", app, writer_session, "Write it.", after=[f"check-{r}" for r in range(40)],
              strict=False)
    results = await flow.run()          # {name: result or exception}

``add`` runs any async function; ``turn`` is the shortcut for one
:meth:`hoppers.App.submit`.  A step's session and message may be functions
of the finished steps' results, for work that depends on earlier output.
By default a step whose dependency failed is skipped (its result is a
:class:`Skipped`); pass ``strict=False`` to run it anyway with whatever
finished.
"""

from __future__ import annotations

import asyncio
from typing import Any, Awaitable, Callable, Iterable, Mapping

Step = Callable[[Mapping[str, Any]], Awaitable[Any]]


class Skipped(Exception):
    """A step did not run because a step it needed failed."""


class Flow:
    def __init__(self) -> None:
        self._steps: dict[str, tuple[Step, tuple[str, ...], bool]] = {}

    def add(self, name: str, fn: Step, after: Iterable[str] = (), *, strict: bool = True) -> None:
        """Add a step.  *fn* gets ``{dependency name: result}`` and returns the step's result."""
        if name in self._steps:
            raise ValueError(f"duplicate step {name!r}")
        self._steps[name] = (fn, tuple(after), strict)

    def turn(
        self,
        name: str,
        app: Any,
        session: Any,
        message: Any,
        after: Iterable[str] = (),
        *,
        strict: bool = True,
    ) -> None:
        """Add one ``app.submit(session, message)``.  *session* and *message* may be ``fn(results)``."""

        async def run(results: Mapping[str, Any]) -> Any:
            s = session(results) if callable(session) else session
            m = message(results) if callable(message) else message
            return await app.submit(s, m)

        self.add(name, run, after, strict=strict)

    def _check(self) -> None:
        for name, (_, deps, _) in self._steps.items():
            for d in deps:
                if d not in self._steps:
                    raise ValueError(f"step {name!r} needs unknown step {d!r}")
        state: dict[str, int] = {}

        def visit(n: str) -> None:
            if state.get(n) == 2:
                return
            if state.get(n) == 1:
                raise ValueError(f"cycle through step {n!r}")
            state[n] = 1
            for d in self._steps[n][1]:
                visit(d)
            state[n] = 2

        for n in self._steps:
            visit(n)

    async def run(self) -> dict[str, Any]:
        """Run every step; return ``{name: result}`` where a failed step's value is its exception."""
        self._check()
        tasks: dict[str, asyncio.Task[Any]] = {}
        results: dict[str, Any] = {}

        async def go(name: str) -> None:
            fn, deps, strict = self._steps[name]
            if deps:
                await asyncio.gather(*(tasks[d] for d in deps))
            dep_results = {d: results[d] for d in deps}
            if strict and any(isinstance(v, BaseException) for v in dep_results.values()):
                results[name] = Skipped(f"{name}: a step it needed failed")
                return
            try:
                results[name] = await fn(dep_results)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                results[name] = exc

        # Create in dependency order so every task exists before a dependent awaits it.
        order: list[str] = []
        seen: set[str] = set()

        def topo(n: str) -> None:
            if n in seen:
                return
            seen.add(n)
            for d in self._steps[n][1]:
                topo(d)
            order.append(n)

        for n in self._steps:
            topo(n)
        for n in order:
            tasks[n] = asyncio.create_task(go(n))
        try:
            await asyncio.gather(*tasks.values())
        except BaseException:
            for t in tasks.values():
                t.cancel()
            raise
        return {n: results[n] for n in self._steps}
