"""Goal-driven swarm: many agents, one goal, one supervisor.

You state a goal and a budget.  A supervisor splits the goal into tasks, runs
them on the App's queues, watches progress, cost and drift, and decides when
the goal is met.

    swarm = hop.Swarm(
        "Is theory X peer-reviewed? Cite sources.",
        workers={"researcher": hop.Agent("Find evidence. Cite as [@id].", llm=llm)},
        supervisor=hop.Agent("You supervise a research swarm.", llm=strong_llm),
        budget=hop.Budget(max_cost=5, prices=PRICES),
        done_when="every claim has a citation",
    )
    async for ev in swarm.events():     # optional live progress
        print(ev.kind, ev.data)
    outcome = await swarm.run()         # or just await run()

What the supervisor does
------------------------
* **Plan.**  One supervisor call turns the goal into a task graph (JSON).
  Code rejects unknown roles, missing needs, cycles and oversize plans.
* **Watch (no model call, every tick).**  Budget, deadline, circuit breaker,
  stalled tasks, duplicate briefs and duplicate work (a running task whose
  searches and fetches mostly repeat another task's is cancelled and its
  dependents are pointed at the earlier task).  It slows down near the budget, pauses
  while the circuit is open and stops at the budget or deadline.
* **Review (one supervisor call every ``review_every`` finished tasks).**
  Checks drift and gaps and answers with actions from a closed set:
  ``add_tasks``, ``cancel_task``, ``redirect``, ``finish``, ``stop``.
  Anything else is dropped.  The supervisor has no tools.
* **Progress.**  The plan includes 3 to 8 criteria that together mean the goal
  is answered.  Every review scores each as covered, partial or missing, giving
  a progress number against cost.  All covered finishes early.
* **Pivot.**  No gain over ``patience`` reviews means the approach is not
  working.  The supervisor diagnoses why, drops the remaining plan and sets a
  different one that must not repeat what failed.  After ``max_pivots`` pivots
  (or when the budget is nearly spent) it stops with a ``partial`` outcome.
* **Finish.**  The supervisor writes the answer, then checks ``done_when``.
  If something is missing and budget remains it adds fix tasks and repeats.
  Otherwise the outcome is ``partial`` with notes.

Workers cite sources as ``[@id]``.  Citations in the answer that no worker
or source produced are reported in ``notes`` as unsupported.
"""

from __future__ import annotations

import asyncio
import json
import re
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Mapping, Sequence

from hoppers.core.agent import Agent
from hoppers.core.app import App
from hoppers.guard import Budget, BudgetExceeded
from hoppers.tools import Tool

SUPERVISOR = "supervisor"
_WRAP = "~wrap"   # tool-free copy of a worker role, used to write up a task that ran out of steps

_CITE = re.compile(r"(?:\[|[;,]\s*)@([^\s\]\[;,]+)")
_URL = re.compile(r"https?://[^\s\]\[)\"'<>,;]+")
_NUM = re.compile(r"\d+(?:\.\d+)?")
def _norm(v: Any) -> Any:
    if isinstance(v, str):
        v = " ".join(v.lower().split())
        return v.split("#")[0].rstrip("/") if v.startswith("http") else v
    if isinstance(v, dict):
        return {k: _norm(x) for k, x in sorted(v.items())}
    if isinstance(v, list):
        return [_norm(x) for x in v]
    return v


def _call_key(name: str, args: Any) -> str:
    return name + json.dumps(_norm(args or {}), sort_keys=True, default=str)


_WORD = re.compile(r"[a-z0-9]+")
_JSON = re.compile(r"\{.*\}", re.S)

PENDING, RUNNING, DONE, FAILED, CANCELLED = "pending", "running", "done", "failed", "cancelled"
_TERMINAL = {DONE, FAILED, CANCELLED}

_PLAN_RULES = (
    "Answer with JSON only: "
    '{"criteria": ["<check>"], "tasks": [{"id": "t1", "role": "<worker role>", "brief": "<what to do>", "needs": ["<task id>"]}]}. '
    "criteria: 3 to 8 short checks that together mean the goal is answered. "
    "A task may only need tasks listed before it. Keep the graph shallow (at most three levels) and tasks "
    "independent where you can. Stay strictly on the goal: no tasks on neighbouring topics."
)
_REVIEW_RULES = (
    "Answer with JSON only: "
    '{"on_goal": true, "coverage": {"1": "covered|partial|missing"}, "actions": [<action>]}. '
    "coverage scores every numbered criterion from the finished findings only: a criterion is covered "
    "only if the findings agree on it; if findings conflict, mark it partial. Actions: "
    '{"type":"add_tasks","tasks":[{"id","role","brief","needs"}]}, '
    '{"type":"cancel_task","id":"..."}, {"type":"redirect","id":"...","brief":"..."}, '
    '{"type":"finish"}, {"type":"stop","reason":"..."}, {"type":"pivot","reason":"..."}. Cancel tasks that drift '
    "from the goal. Ask for a pivot when the approach has hit a dead end, for example when the team concludes "
    "the goal cannot be done as stated. Use no actions when all is well."
)


@dataclass
class Task:
    id: str
    role: str
    brief: str
    needs: list[str] = field(default_factory=list)
    status: str = PENDING
    result: str = ""
    error: str = ""
    attempts: int = 0
    started: float = 0.0
    calls: list[str] = field(default_factory=list)
    sources: set[str] = field(default_factory=set)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id, "role": self.role, "brief": self.brief, "needs": list(self.needs),
            "status": self.status, "result": self.result, "error": self.error, "attempts": self.attempts,
            "calls": len(self.calls),
        }


@dataclass
class SwarmEvent:
    kind: str
    data: dict[str, Any]
    at: float


@dataclass
class Outcome:
    """What a swarm returns.  ``status`` is done, partial, stopped or over_budget."""

    status: str
    answer: str
    citations: list[str]
    tasks: list[dict[str, Any]]
    spend: dict[str, Any]
    notes: list[str]
    progress: dict[str, Any] = field(default_factory=dict)
    overlap: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


class SwarmError(RuntimeError):
    """The supervisor could not produce a usable plan."""


def _json(text: str) -> dict[str, Any]:
    m = _JSON.search(text or "")
    if not m:
        raise ValueError("no JSON object in reply")
    data = json.loads(m.group(0))
    if not isinstance(data, dict):
        raise ValueError("reply is not a JSON object")
    return data


def _clip(text: str, head: int = 100, tail: int = 160) -> str:
    """Start and end of a result: answers and verdicts usually sit at the end."""
    text = " ".join(text.split())
    return text if len(text) <= head + tail else f"{text[:head]} ... {text[-tail:]}"


def _similar(a: str, b: str) -> float:
    x, y = set(_WORD.findall(a.lower())), set(_WORD.findall(b.lower()))
    return len(x & y) / len(x | y) if x and y else 0.0


class _Watch:
    """Observer that tells the swarm which tool calls each task makes."""

    def __init__(self, swarm: "Swarm") -> None:
        self.swarm = swarm

    def on_tool_call(self, e: Any) -> None:
        self.swarm._saw_call(e)


class Swarm:
    """Run many agents toward one goal.  See the module docstring.

    Parameters
    ----------
    goal:
        The goal in plain language.
    workers:
        ``{role: Agent}``.  Tasks run on these roles.
    supervisor:
        Agent used to plan, review and write.  Defaults to a plain agent on the
        first worker's model; pass a stronger one to set it separately.
    budget:
        :class:`~hoppers.Budget` shared by workers and supervisor.
    sources:
        Optional source ids or texts given to every worker as context.
    done_when:
        Plain-language acceptance test checked before finishing.
    answer_format:
        How the final answer must look, for example ``one line: ANSWER: <value>``.  Replaces the
        default instruction to keep ``[@id]`` citations.
    max_agents:
        Most tasks running at once.  ``max_tasks`` caps the whole plan.
    deadline, task_timeout:
        Seconds for the whole swarm, and for one task before it is retried.
    review_every:
        Finished tasks between supervisor reviews.
    patience:
        Reviews without any gain in progress before the swarm stops as stalled.
    max_pivots:
        How many times a stalled swarm may change its approach before it stops.
    pivot_hints:
        What changing approach means for this kind of goal (for example "switch from blogs to papers,
        narrow the question"), shown to the supervisor in every review and pivot.
    record_decisions:
        Keep every supervisor decision (the state it saw, the prompt, the reply, what was applied) in
        :attr:`decisions`, and the run in :meth:`trajectory`: data for evaluating or training a
        supervisor policy later.  Default ``True``.
    reserve:
        Share of the budget kept for the write-up (default 0.1): work stops at ``1 - reserve`` of the
        budget and the answer is written from the finished tasks, so a run that runs out of money
        still returns what it found (status ``over_budget``).
    tick:
        Seconds between supervisor checks.
    state:
        A dict from :meth:`state` to resume: finished tasks are kept, the rest rerun.
    tools:
        :class:`~hoppers.Tool` objects the workers may call.
    app_options:
        Extra :class:`~hoppers.App` options, such as ``profile="bulk"``.
    """

    def __init__(
        self,
        goal: str,
        *,
        workers: Mapping[str, Agent],
        supervisor: Agent | None = None,
        budget: Budget | None = None,
        sources: Sequence[str] = (),
        done_when: str = "",
        answer_format: str = "",
        max_agents: int = 16,
        max_tasks: int = 60,
        deadline: float | None = None,
        task_timeout: float = 300.0,
        review_every: int = 4,
        patience: int = 2,
        max_pivots: int = 2,
        reserve: float = 0.1,
        pivot_hints: str = "",
        record_decisions: bool = True,
        tick: float = 0.25,
        state: Mapping[str, Any] | None = None,
        tools: Sequence[Tool] = (),
        app_options: Mapping[str, Any] | None = None,
    ) -> None:
        if not workers:
            raise ValueError("Swarm needs at least one worker agent.")
        if SUPERVISOR in workers:
            raise ValueError(f"{SUPERVISOR!r} is reserved; pass the supervisor with supervisor=.")
        if max_agents < 1 or max_tasks < 1 or review_every < 1:
            raise ValueError("max_agents, max_tasks and review_every must be >= 1.")
        first = next(iter(workers.values()))
        self.goal = goal
        self.workers = dict(workers)
        self.supervisor = supervisor or Agent(
            "You supervise a swarm of agents working toward one goal. Reply exactly as asked.", llm=first.llm
        )
        self.budget = budget or Budget()
        self.sources = list(sources)
        self.done_when = done_when
        self.answer_format = answer_format
        self.max_agents = max_agents
        self.max_tasks = max_tasks
        self.deadline = deadline
        self.task_timeout = task_timeout
        self.review_every = review_every
        self.patience = max(1, patience)
        self.criteria: list[str] = []
        self.coverage: dict[int, str] = {}
        self.progress_log: list[dict[str, Any]] = []
        self.overlaps: list[dict[str, Any]] = []
        self._stalled = False
        self.max_pivots = max(0, max_pivots)
        if not 0 <= reserve < 1:
            raise ValueError("reserve must be in [0, 1).")
        self.reserve = reserve
        self.pivot_hints = pivot_hints.strip()
        self.record_decisions = record_decisions
        self.decisions: list[dict[str, Any]] = []
        self._last_exchange: dict[str, str] = {}
        self._outcome_rec: dict[str, Any] = {}
        self.pivot_log: list[dict[str, Any]] = []
        self._want_pivot = False
        self._log_start = 0
        self._fix_raw: list[Any] = []
        self._pivot_reason = ""
        self.tick = tick
        self.tools = list(tools)
        self.app_options = {"max_steps": 12, "change_role": False, **(app_options or {})}
        self.app_options["observers"] = [*self.app_options.get("observers", ()), _Watch(self)]
        self.id = uuid.uuid4().hex[:8]
        self.tasks: dict[str, Task] = {}
        self.notes: list[str] = []
        self.limit = max_agents
        self._app: App | None = None
        self._sup_app: App | None = None
        self._running: dict[str, asyncio.Task[Any]] = {}
        self._events: asyncio.Queue[SwarmEvent | None] = asyncio.Queue()
        self._cancel = False
        self._started = 0.0
        self._calls = 0
        if state:
            self._load(state)

    # ------------------------------------------------------------------ public

    async def events(self) -> AsyncIterator[SwarmEvent]:
        """Yield progress events until the swarm ends.  Start :meth:`run` as a task first."""
        while True:
            ev = await self._events.get()
            if ev is None:
                return
            yield ev

    def cancel(self) -> None:
        """Ask the swarm to stop at the next tick; the outcome is ``stopped``."""
        self._cancel = True

    def state(self) -> dict[str, Any]:
        """JSON-safe state: goal and every task.  Pass it as ``state=`` to resume."""
        return {"goal": self.goal, "tasks": [t.to_dict() for t in self.tasks.values()], "notes": list(self.notes),
                "criteria": list(self.criteria), "coverage": {str(k): v for k, v in self.coverage.items()},
                "progress_log": list(self.progress_log), "pivot_log": list(self.pivot_log)}

    def status(self) -> dict[str, Any]:
        """JSON-safe live view: task counts, spend, queues."""
        counts: dict[str, int] = {}
        for t in self.tasks.values():
            counts[t.status] = counts.get(t.status, 0) + 1
        out: dict[str, Any] = {"id": self.id, "limit": self.limit, "tasks": counts, "spend": self._spend(),
                               "progress": self._progress()}
        if self._app is not None:
            out["queues"] = self._app.snapshot()["queues"]
        return out

    async def run(self) -> Outcome:
        """Run the swarm to the end and return the :class:`Outcome`."""
        self._started = time.monotonic()
        # The supervisor gets its own app with no tools: it only plans and judges, and some
        # reasoning models refuse a request that offers tools.
        sup_opts = {k: v for k, v in self.app_options.items() if k != "observers"}
        try:
            async with App(dict(self.workers), self.tools, budget=self.budget, **self.app_options) as app, \
                    App({SUPERVISOR: self.supervisor, **{r + _WRAP: a for r, a in self.workers.items()}},
                        budget=self.budget, **sup_opts) as sup_app:
                self._app, self._sup_app = app, sup_app
                return await self._drive()
        finally:
            self._app = self._sup_app = None
            self._events.put_nowait(None)

    # --------------------------------------------------------------- internals

    def _emit(self, kind: str, **data: Any) -> None:
        self._events.put_nowait(SwarmEvent(kind, data, time.time()))

    def _load(self, state: Mapping[str, Any]) -> None:
        for d in state.get("tasks", []):
            t = Task(d["id"], d["role"], d["brief"], list(d.get("needs", [])), d.get("status", PENDING),
                     d.get("result", ""), d.get("error", ""), d.get("attempts", 0))
            if t.status == RUNNING or (t.status == FAILED and t.attempts < 2):
                t.status = PENDING
            self.tasks[t.id] = t
        self.notes = list(state.get("notes", []))
        self.criteria = list(state.get("criteria", []))
        self.coverage = {int(k): v for k, v in state.get("coverage", {}).items()}
        self.progress_log = list(state.get("progress_log", []))
        self.pivot_log = list(state.get("pivot_log", []))
        self._log_start = len(self.progress_log)

    def _spend(self) -> dict[str, Any]:
        s = self.budget.spend.total
        return {"calls": s.calls, "prompt_tokens": s.prompt_tokens, "output_tokens": s.output_tokens,
                "cost": s.cost, "elapsed": round(time.monotonic() - self._started, 2) if self._started else 0.0}

    def _pressure(self) -> float:
        """How much of the tightest budget limit is used, 0 to 1+."""
        s, b = self.budget.spend.total, self.budget
        fr = [0.0]
        if b.max_tokens:
            fr.append((s.prompt_tokens + s.output_tokens) / b.max_tokens)
        if b.max_cost:
            fr.append(s.cost / b.max_cost)
        return max(fr)

    def _circuit_open(self) -> bool:
        breakers = {**(getattr(self._app, "_breakers", {}) or {}), **(getattr(self._sup_app, "_breakers", {}) or {})}
        return any(b.state == "open" for b in breakers.values())

    async def _ask(self, text: str, label: str) -> str:
        assert self._sup_app is not None
        self._calls += 1
        sid = f"{self.id}:{SUPERVISOR}:{label}:{self._calls}"
        s = self._sup_app.session(sid, role=SUPERVISOR, instruction=f"Goal: {self.goal}")
        res = await self._sup_app.submit(s, text)
        return res.response.content or ""

    async def _ask_json(self, text: str, label: str) -> dict[str, Any]:
        last: Exception | None = None
        for attempt in range(2):
            prompt = text if attempt == 0 else f"{text}\n\nYour last reply was not valid ({last}). JSON only."
            raw = ""
            try:
                raw = await self._ask(prompt, label)
                return _json(raw)
            except (ValueError, json.JSONDecodeError) as exc:
                last = exc
            finally:
                self._last_exchange = {"prompt": prompt, "reply": raw}
        raise SwarmError(f"supervisor gave no valid JSON for {label}: {last}")

    def _validate(self, raw: Any, known: dict[str, Task], slack: int = 0) -> tuple[list[Task], list[str]]:
        """Check proposed tasks; return the good ones and the reasons for the rest."""
        good: list[Task] = []
        bad: list[str] = []
        pool = dict(known)
        for d in raw if isinstance(raw, list) else []:
            try:
                tid, role, brief = str(d["id"]), str(d["role"]), str(d["brief"]).strip()
            except (KeyError, TypeError):
                bad.append("task missing id, role or brief")
                continue
            needs = [str(n) for n in d.get("needs") or []]
            if tid in pool:
                bad.append(f"{tid}: duplicate id")
            elif role not in self.workers:
                bad.append(f"{tid}: unknown role {role!r}")
            elif not brief:
                bad.append(f"{tid}: empty brief")
            elif any(n not in pool for n in needs):
                bad.append(f"{tid}: needs an unknown or later task")
            elif len(pool) >= self.max_tasks + slack:
                bad.append(f"{tid}: over the {self.max_tasks}-task limit")
            elif any(t.status != CANCELLED and _similar(brief, t.brief) >= 0.8 for t in pool.values()):
                bad.append(f"{tid}: duplicates an existing task")
            else:
                t = Task(tid, role, brief, needs)
                pool[tid] = t
                good.append(t)
        return good, bad

    def _add(self, raw: Any, where: str) -> int:
        good, bad = self._validate(raw, self.tasks, slack={"finish": 4, "pivot": 6}.get(where, 0))
        for t in good:
            self.tasks[t.id] = t
            self._emit("task_added", id=t.id, role=t.role, brief=t.brief, needs=t.needs, by=where)
        for why in bad:
            self.notes.append(f"{where}: rejected {why}")
            self._emit("rejected", reason=why, by=where)
        return len(good)

    async def _plan(self) -> None:
        obs = self._observe()
        src = f"\nSources: {self.sources}" if self.sources else ""
        data = await self._ask_json(
            f"Plan the work. Worker roles: {self._roles_text()}. Up to {self.max_tasks} tasks.{src}\n"
            f"Done when: {self.done_when or 'the goal is answered'}\n{_PLAN_RULES}",
            "plan",
        )
        crit = data.get("criteria")
        if isinstance(crit, list):
            self.criteria = [str(c).strip() for c in crit if str(c).strip()][:8]
        before = set(self.tasks)
        added = self._add(data.get("tasks"), "plan")
        self._record("plan", obs, data, added=sorted(set(self.tasks) - before))
        if not added:
            raise SwarmError("the plan has no usable tasks")

    # ------------------------------------------------ overlap and progress

    def _saw_call(self, e: Any) -> None:
        parts = str(e.session_id).split(":")
        t = self.tasks.get(parts[1]) if len(parts) >= 3 and parts[0] == self.id else None
        if t is not None and t.status == RUNNING:
            t.calls.append(_call_key(e.name, getattr(e, "args", None)))

    @staticmethod
    def _share(a: list[str], b: list[str]) -> float:
        """Fraction of calls in *a* that repeat a call in *b* (same or nearly the same)."""
        if not a:
            return 0.0
        hit = sum(1 for x in a if any(x == y or _similar(x, y) >= 0.85 for y in b))
        return hit / len(a)

    def _related(self, a: Task, b: Task) -> bool:
        return a.id in b.needs or b.id in a.needs

    def _check_overlap(self) -> None:
        """Cancel a running task whose calls mostly repeat an earlier task's."""
        for r in [t for t in self.tasks.values() if t.status == RUNNING and len(t.calls) >= 4]:
            for o in self.tasks.values():
                if (o is r or o.role != r.role or self._related(r, o) or len(o.calls) < 3
                        or o.status not in (RUNNING, DONE) or o.started > r.started):
                    continue
                share = self._share(r.calls, o.calls)
                if share >= 0.6:
                    self._overlap("repeat", r.id, o.id, share)
                    self._cancel_task(r, f"duplicate work: {share:.0%} of its calls repeat {o.id}")
                    for t in self.tasks.values():
                        if r.id in t.needs:
                            t.needs = list(dict.fromkeys(o.id if n == r.id else n for n in t.needs))
                    break

    def _overlap(self, kind: str, a: str, b: str, share: float) -> None:
        rec = {"kind": kind, "task": a, "other": b, "share": round(share, 2)}
        self.overlaps.append(rec)
        self.notes.append(f"overlap ({kind}): {a} and {b}, {share:.0%}")
        self._emit("overlap", **{("how" if k == "kind" else k): v for k, v in rec.items()})

    def _source_overlap(self, t: Task) -> None:
        t.sources = {u.rstrip(".") for u in _URL.findall(t.result)}
        if len(t.sources) < 3:
            return
        for o in self.tasks.values():
            if o is t or o.status != DONE or o.role != t.role or self._related(o, t) or len(o.sources) < 3:
                continue
            j = len(t.sources & o.sources) / len(t.sources | o.sources)
            if j >= 0.7:
                self._overlap("sources", t.id, o.id, j)

    def _progress(self) -> float | None:
        if not self.criteria:
            return None
        score = {"covered": 1.0, "partial": 0.5}
        return sum(score.get(self.coverage.get(i + 1, "missing"), 0.0) for i in range(len(self.criteria))) / len(self.criteria)

    def _progress_report(self) -> dict[str, Any]:
        return {"score": self._progress(),
                "criteria": [{"text": c, "status": self.coverage.get(i + 1, "missing")} for i, c in enumerate(self.criteria)],
                "history": list(self.progress_log), "pivots": list(self.pivot_log)}

    def _score_review(self, data: dict[str, Any]) -> bool:
        """Record the coverage from a review.  Returns True if the swarm should wrap up."""
        cov = data.get("coverage")
        if not self.criteria or not isinstance(cov, dict):
            return False
        for k, v in cov.items():
            if str(k).isdigit() and 1 <= int(k) <= len(self.criteria) and v in ("covered", "partial", "missing"):
                self.coverage[int(k)] = v
        p = self._progress() or 0.0
        sp = self._spend()
        done = sum(1 for t in self.tasks.values() if t.status == DONE)
        self.progress_log.append({"progress": round(p, 3), "cost": sp["cost"], "elapsed": sp["elapsed"], "done": done})
        self._emit("progress", progress=round(p, 3), cost=sp["cost"], done=done)
        if p >= 1.0:
            self.notes.append("all criteria covered; finished early")
            return True
        n = self.patience
        log = self.progress_log[self._log_start:]
        if len(log) > n:
            before = log[-1 - n]
            if p <= before["progress"] and done > before["done"]:
                if len(self.pivot_log) < self.max_pivots and self._pressure() < 0.7:
                    self._want_pivot = True
                    return False
                self._stalled = True
                self.notes.append(f"stalled: no progress in {n} reviews (progress {p:.0%}, cost {sp['cost']:.4f})")
                return True
        return False

    def _roles_text(self) -> str:
        return "; ".join(f"{r} ({a.instructions.strip().splitlines()[0][:100]})" for r, a in self.workers.items())

    def _ready(self) -> list[Task]:
        out = []
        for t in self.tasks.values():
            if t.status != PENDING:
                continue
            deps = [self.tasks[n] for n in t.needs]
            if all(d.status in _TERMINAL for d in deps):
                out.append(t)
        return out

    def _launch(self, t: Task) -> None:
        t.status, t.started = RUNNING, time.monotonic()
        t.attempts += 1
        self._emit("task_started", id=t.id, role=t.role, attempt=t.attempts)
        self._running[t.id] = asyncio.create_task(self._work(t))

    async def _work(self, t: Task) -> None:
        assert self._app is not None
        self.budget.check("")
        ctx = "\n\n".join(
            f"[result of {n}]\n{self.tasks[n].result}" for n in t.needs if self.tasks[n].status == DONE
        )
        src = f"Sources: {self.sources}\n" if self.sources else ""
        msg = f"Overall goal: {self.goal}\n{src}Your task ({t.id}): {t.brief}"
        if ctx:
            msg += f"\n\nInput from earlier tasks:\n{ctx}"
        s = self._app.session(f"{self.id}:{t.id}:{t.attempts}", role=t.role, instruction=t.brief)
        res = await self._app.submit(s, msg)
        t.result = res.response.content or ""
        if not t.result.strip() and res.reason == "step_limit":
            # Out of tool steps with no reply: one tool-free call writes up what was found.
            t.result = await self._wrap_up(t, msg, s.history)
            if t.result.strip():
                self._emit("task_wrapped", id=t.id)
        if not t.result.strip():
            raise RuntimeError("no answer (step limit)" if res.reason == "step_limit" else "empty answer")

    async def _wrap_up(self, t: Task, msg: str, history: Sequence[Any], limit: int = 40_000) -> str:
        assert self._sup_app is not None
        lines: list[str] = []
        for m in history:
            if m.author == "user":
                continue
            if m.author == "tool":
                body = m.content or ""
                lines.append("RESULT: " + (body if len(body) <= 4000 else body[:1500] + " ... " + body[-2500:]))
                continue
            if m.content:
                lines.append(m.content)
            for tc in m.tool_calls or ():
                lines.append(f"CALL {tc.name}({json.dumps(tc.args)[:2000]})")
        work = "\n".join(lines)
        if len(work) > limit:
            work = "...(earlier work cut)...\n" + work[-limit:]
        text = (f"{msg}\n\nYou already worked on this task and used all your tool steps. Your work so far "
                f"(tool calls and their results):\n{work}\n\nNo more tools. Give your reply now, from this work "
                "only, in the form your instructions ask for; say what is still unchecked.")
        s = self._sup_app.session(f"{self.id}:{t.id}:{t.attempts}:wrap", role=t.role + _WRAP, instruction=t.brief)
        res = await self._sup_app.submit(s, text)
        return res.response.content or ""

    def _collect(self) -> int:
        """Record finished task runs.  Returns how many ended."""
        n = 0
        for tid, fut in list(self._running.items()):
            if not fut.done():
                continue
            del self._running[tid]
            t = self.tasks[tid]
            if t.status == CANCELLED:
                continue
            exc = None if fut.cancelled() else fut.exception()
            if fut.cancelled() or exc is not None:
                t.error = "timed out" if fut.cancelled() else f"{type(exc).__name__}: {exc}"
                over = isinstance(exc, BudgetExceeded)
                t.status = FAILED if over or t.attempts >= 2 else PENDING
                self._emit("task_failed" if t.status == FAILED else "task_retry", id=tid, error=t.error)
            else:
                t.status, t.error = DONE, ""
                self._source_overlap(t)
                self._emit("task_done", id=tid, chars=len(t.result))
            n += 1
        return n

    def _cancel_task(self, t: Task, why: str) -> None:
        if t.status in _TERMINAL:
            return
        fut = self._running.pop(t.id, None)
        if fut is not None:
            fut.cancel()
        t.status, t.error = CANCELLED, why
        self._emit("task_cancelled", id=t.id, reason=why)

    def _watch(self) -> str | None:
        """The no-model checks.  Returns a stop reason, or None."""
        if self._cancel:
            return "cancelled"
        if self.deadline is not None and time.monotonic() - self._started >= self.deadline:
            return "deadline"
        if self._pressure() >= 1.0 - self.reserve:
            return "budget"
        now = time.monotonic()
        for tid, fut in list(self._running.items()):
            if now - self.tasks[tid].started > self.task_timeout:
                fut.cancel()
                self.notes.append(f"{tid}: stalled over {self.task_timeout:.0f}s")
        seen: list[Task] = []
        for t in self.tasks.values():
            if t.status == CANCELLED:
                continue
            dup = next((o for o in seen if _similar(t.brief, o.brief) >= 0.9), None)
            if dup is not None and t.status == PENDING:
                self._cancel_task(t, f"duplicate of {dup.id}")
            else:
                seen.append(t)
        self._check_overlap()
        # Slow down near the budget; speed back up when there is room.
        self.limit = max(1, self.max_agents // 2) if self._pressure() >= 0.8 else self.max_agents
        return None

    def _hints(self) -> str:
        return f"\nChanging approach for this kind of goal: {self.pivot_hints}\n" if self.pivot_hints else ""

    def _observe(self) -> dict[str, Any]:
        """The swarm state a supervisor decision is made from (JSON-safe, compact)."""
        return {
            "spend": self._spend(), "pressure": round(self._pressure(), 3), "progress": self._progress(),
            "coverage": [self.coverage.get(i + 1, "missing") for i in range(len(self.criteria))],
            "criteria": list(self.criteria), "pivots_used": len(self.pivot_log), "overlaps": len(self.overlaps),
            "tasks": [{"id": t.id, "role": t.role, "status": t.status, "attempts": t.attempts,
                       "needs": list(t.needs), "brief": t.brief[:300], "result": _clip(t.result or t.error, 300, 500)}
                      for t in self.tasks.values()],
        }

    def _diff(self, before: dict[str, str]) -> dict[str, list[str]]:
        now = {t.id: t.status for t in self.tasks.values()}
        return {"added": sorted(set(now) - set(before)),
                "cancelled": sorted(i for i, st in now.items() if st == CANCELLED and before.get(i) not in (None, CANCELLED))}

    def _record(self, kind: str, obs: dict[str, Any], action: dict[str, Any] | None, **applied: Any) -> None:
        if not self.record_decisions:
            return
        self.decisions.append({"n": len(self.decisions) + 1, "kind": kind, "state": obs,
                               "prompt": self._last_exchange.get("prompt", ""),
                               "reply": self._last_exchange.get("reply", ""),
                               "action": action, "applied": applied})
        self._last_exchange = {}

    def trajectory(self, reward: float | None = None, **info: Any) -> dict[str, Any]:
        """The run as one JSON-safe record: goal, every supervisor decision and the result.

        *reward* is yours to give (for example 1.0 for a correct answer); *info* is stored as-is.
        Append it to a JSONL file to build a dataset of supervisor decisions."""
        return {"swarm": self.id, "goal": self.goal, "done_when": self.done_when, "pivot_hints": self.pivot_hints,
                "roles": {r: a.instructions[:500] for r, a in self.workers.items()},
                "decisions": list(self.decisions), "outcome": dict(self._outcome_rec), "reward": reward, "info": info}

    def _digest(self) -> str:
        lines = []
        for t in self.tasks.values():
            r = _clip(t.result or t.error)
            lines.append(f"- {t.id} [{t.role}, {t.status}] {t.brief[:120]} -> {r}")
        s = self._spend()
        if self.criteria:
            lines.append("Criteria (judge from the findings above):")
            lines += [f"  {i + 1}. {c} [now: {self.coverage.get(i + 1, 'missing')}]" for i, c in enumerate(self.criteria)]
        for o in self.overlaps[-5:]:
            lines.append(f"Overlap: {o['task']} and {o['other']} ({o['kind']}, {o['share']:.0%})")
        return "\n".join(lines) + f"\nSpend: {s['calls']} calls, {s['cost']:.4f} cost, {s['elapsed']}s."

    async def _review(self, reason: str) -> bool:
        """One supervisor review.  Returns True if the supervisor asked to finish."""
        obs = self._observe()
        try:
            data = await self._review_call(reason)
        except SwarmError as exc:
            self.notes.append(f"review skipped: {exc}")
            self._record("review", obs, None, error=str(exc))
            return False
        before = {t.id: t.status for t in self.tasks.values()}
        pivots = len(self.pivot_log)
        finish = self._apply(data, reason)
        self._record("review", obs, data, finish=finish, want_pivot=self._want_pivot,
                     pivot_trigger=("supervisor" if self._pivot_reason else "stall") if self._want_pivot else None,
                     **self._diff(before), pivots_before=pivots)
        return finish

    async def _review_call(self, reason: str) -> dict[str, Any]:
        return await self._ask_json(
            f"Review ({reason}). Is the work still on the goal, and what is missing?\n"
            f"Roles: {self._roles_text()}. Done when: {self.done_when or 'the goal is answered'}\n"
            f"Tasks:\n{self._digest()}\n{_REVIEW_RULES}{self._hints()}",
            "review",
        )

    def _apply(self, data: dict[str, Any], reason: str) -> bool:
        self._emit("review", on_goal=bool(data.get("on_goal", True)), reason=reason)
        if data.get("on_goal") is False:
            self.notes.append("review: work drifted from the goal")
        finish = self._score_review(data)
        for a in data.get("actions") or []:
            kind = a.get("type") if isinstance(a, dict) else None
            if kind == "add_tasks":
                self._add(a.get("tasks"), "review")
            elif kind == "cancel_task" and a.get("id") in self.tasks:
                self._cancel_task(self.tasks[a["id"]], "cancelled by supervisor")
            elif kind == "redirect" and a.get("id") in self.tasks and self.tasks[a["id"]].status == PENDING:
                self.tasks[a["id"]].brief = str(a.get("brief") or self.tasks[a["id"]].brief)
                self._emit("task_redirected", id=a["id"])
            elif kind == "finish":
                finish = True
            elif kind == "pivot":
                if len(self.pivot_log) < self.max_pivots and self._pressure() < 0.7:
                    self._want_pivot = True
                    self._pivot_reason = str(a.get("reason") or "")[:300]
                    self.notes.append(f"supervisor asked to pivot: {self._pivot_reason or 'no reason given'}")
                else:
                    self.notes.append("supervisor asked to pivot, but no pivots or budget are left")
            elif kind == "stop":
                self.notes.append(f"supervisor stopped: {a.get('reason', 'no reason given')}")
                self._cancel = True
            else:
                self.notes.append(f"review: dropped action {kind!r}")
        return finish and not self._want_pivot

    async def _pivot(self) -> bool:
        """Change approach after a stall.  Returns False if no new plan could be set."""
        obs = self._observe()
        before_all = {t.id: t.status for t in self.tasks.values()}
        ok = await self._pivot_inner()
        self._record("pivot", obs, self._pivot_data, ok=ok, **self._diff(before_all))
        return ok

    async def _pivot_inner(self) -> bool:
        self._pivot_data: dict[str, Any] | None = None
        p = self._progress() or 0.0
        tried = "\n".join(f"- {t.id} [{t.status}] {t.brief[:120]}" for t in self.tasks.values() if t.status != CANCELLED)
        past = "\n".join(f"- pivot {i + 1}: {x['diagnosis']} -> {x['approach']}" for i, x in enumerate(self.pivot_log))
        try:
            data = await self._ask_json(
                (f"Pivot. The approach has hit a dead end: {self._pivot_reason}\n" if self._pivot_reason else
                 f"Pivot. The swarm is not getting closer to the goal: progress {p:.0%} and no gain over the last "
                 f"{self.patience} reviews.\n")
                + f"Roles: {self._roles_text()}.\n"
                f"Tasks so far:\n{self._digest()}\n"
                + (f"Earlier pivots:\n{past}\n" if past else "")
                + self._hints()
                + "Say why the current approach is failing, then set a different one. Do NOT repeat the tasks, "
                "searches or angles already tried: change the angle, the kind of source, the wording or how the "
                "work is split. Remaining pending tasks are dropped unless you list their ids in keep. "
                'Answer with JSON only: {"diagnosis": "...", "approach": "...", "keep": ["<pending task id>"], '
                '"tasks": [{"id","role","brief","needs"}]}. Up to 6 tasks.',
                "pivot",
            )
        except SwarmError as exc:
            self.notes.append(f"pivot failed: {exc}")
            return False
        self._pivot_data = data
        keep = {str(k) for k in data.get("keep") or []}
        before = {t.id: t.status for t in self.tasks.values()}
        added = self._add((data.get("tasks") or [])[:6], "pivot")
        if not added:
            self.notes.append("pivot gave no usable tasks")
            return False
        for t in self.tasks.values():
            if before.get(t.id) == PENDING and t.id not in keep:
                self._cancel_task(t, "dropped by pivot")
        rec = {"n": len(self.pivot_log) + 1, "diagnosis": str(data.get("diagnosis", ""))[:300],
               "approach": str(data.get("approach", ""))[:300], "progress": round(p, 3),
               "cost": self._spend()["cost"]}
        rec["trigger"] = "supervisor" if self._pivot_reason else "stall"
        self._pivot_reason = ""
        self.pivot_log.append(rec)
        self._log_start = max(0, len(self.progress_log) - 1)
        self.notes.append(f"pivot {rec['n']}: {rec['approach']}")
        self._emit("pivot", **rec)
        return True

    async def _drive(self) -> Outcome:
        try:
            if not self.tasks:
                await self._plan()
        except BudgetExceeded:
            return self._outcome("over_budget", "")
        except SwarmError as exc:
            self.notes.append(str(exc))
            return self._outcome("stopped", "")
        since_review, rounds, reason = 0, 0, None
        try:
            while True:
                if reason is None:
                    reason = self._watch()
                if reason is not None:
                    break
                if not self._circuit_open():
                    for t in self._ready():
                        if len(self._running) >= self.limit:
                            break
                        self._launch(t)
                if self._running:
                    await asyncio.wait(self._running.values(), timeout=self.tick,
                                       return_when=asyncio.FIRST_COMPLETED)
                else:
                    await asyncio.sleep(self.tick if self._circuit_open() else 0)
                since_review += self._collect()
                idle = not self._running and not self._ready()
                if since_review >= self.review_every or (idle and since_review):
                    since_review = 0
                    finish = await self._review("progress")
                    if self._want_pivot:
                        self._want_pivot = False
                        if not await self._pivot():
                            self._stalled, finish = True, True
                            self.notes.append("stalled: could not change approach")
                    if finish:
                        for t in self.tasks.values():
                            if t.status == PENDING:
                                self._cancel_task(t, "supervisor finished early")
                        continue
                if idle and not any(t.status == PENDING for t in self.tasks.values()):
                    rounds += 1
                    answer, missing = await self._finish()
                    if not missing or rounds >= 3:
                        if missing:
                            self.notes.append("not met: " + "; ".join(missing))
                        return self._outcome("partial" if missing or self._stalled else "done", answer)
                    names = {str(d.get("id")): f"fix{rounds}-{d.get('id')}" for d in self._fix_raw if isinstance(d, dict)}
                    raw = [{**d, "id": names[str(d.get("id"))],
                            "needs": [names.get(str(n), n) for n in d.get("needs") or []]}
                           for d in self._fix_raw if isinstance(d, dict) and "id" in d]
                    raw = raw or [{"id": f"fix{rounds}-{i}", "role": next(iter(self.workers)),
                                   "brief": f"Work on the goal itself to resolve this gap: {m}", "needs": []}
                                  for i, m in enumerate(missing)]
                    added = self._add(raw, "finish")
                    if not added:
                        self.notes.append("not met: " + "; ".join(missing))
                        return self._outcome("partial", answer)
        except BudgetExceeded:
            reason = "budget"
        finally:
            for t in self.tasks.values():
                if reason is not None or self._cancel:
                    self._cancel_task(t, reason or "cancelled")
            for fut in self._running.values():
                fut.cancel()
            self._running.clear()
        if self._cancel and reason in (None, "cancelled"):
            reason = "cancelled"
        self.notes.append(f"stopped: {reason}")
        if self.record_decisions:
            self.decisions.append({"n": len(self.decisions) + 1, "kind": "rule", "state": self._observe(),
                                   "prompt": "", "reply": "", "action": {"type": "stop", "reason": reason}, "applied": {}})
        answer = ""
        if any(t.status == DONE for t in self.tasks.values()):
            try:   # the reserve pays for this when the budget stopped the work
                answer, _ = await self._write()
            except Exception as exc:  # noqa: BLE001
                self.notes.append(f"could not write the answer: {type(exc).__name__}: {exc}")
        return self._outcome("over_budget" if reason == "budget" else "stopped", answer)

    async def _write(self) -> tuple[str, list[str]]:
        done = [t for t in self.tasks.values() if t.status == DONE]
        body = "\n\n".join(f"## {t.id}: {t.brief}\n{t.result}" for t in done)
        answer = await self._ask(
            f"Write the final answer to the goal from these results. "
            f"{self.answer_format or 'Keep every citation as [@id].'}\n\n{body}",
            "write",
        )
        return answer, []

    async def _finish(self) -> tuple[str, list[str]]:
        answer, _ = await self._write()
        if not self.done_when:
            return answer, []
        obs = self._observe()
        try:
            data = await self._verify(answer)
        except SwarmError as exc:
            self.notes.append(f"not verified: {exc}")
            self._record("verify", obs, None, error=str(exc), draft=answer)
            return answer, []
        self._record("verify", obs, data, draft=answer)
        missing = [str(m) for m in data.get("missing") or []] if not data.get("met") else []
        self._fix_raw = data.get("tasks") if not data.get("met") and isinstance(data.get("tasks"), list) else []
        if not data.get("met") and not missing:
            missing = [f"meet: {self.done_when}"]
        return answer, missing

    async def _verify(self, answer: str) -> dict[str, Any]:
        return await self._ask_json(
            f"Done when: {self.done_when}\nWhat the team found:\n{self._digest()}\nDraft answer:\n{answer}\n"
            "Judge from the findings, not from the draft alone. Answer with JSON only: "
            '{"met": true, "missing": ["<what is still missing>"], "tasks": [{"id","role","brief","needs"}]}. '
            f"Roles: {self._roles_text()}. If not met, give concrete tasks that do real work toward the missing "
            "part: each a self-contained instruction about the goal itself, never about the process or the team.",
            "verify",
        )

    def _known_cites(self) -> set[str]:
        known: set[str] = set()
        for t in self.tasks.values():
            if t.status == DONE:
                known.update(_CITE.findall(t.result))
                known.update(u.rstrip(".") for u in _URL.findall(t.result))
        known.update(s for s in self.sources if " " not in s)
        return known

    def _audit_numbers(self, answer: str) -> list[str]:
        """Numbers in a cited line that no finding from that source contains."""
        texts = [t.result for t in self.tasks.values() if t.status == DONE]
        out = []
        for line in answer.splitlines():
            urls = _CITE.findall(line)
            nums = set(_NUM.findall(_CITE.sub("", _URL.sub("", line))))
            if not urls or not nums:
                continue
            pool = " ".join(x for x in texts if any(u in x for u in urls))
            missing = sorted(n for n in nums if n not in set(_NUM.findall(pool)))
            if missing:
                out.append(f"{', '.join(missing)} in: {line.strip()[:80]}")
        return out

    def _outcome(self, status: str, answer: str) -> Outcome:
        cites = list(dict.fromkeys(_CITE.findall(answer)))
        known = self._known_cites()
        bad = [c for c in cites if c not in known]
        if bad:
            self.notes.append("unsupported citations: " + ", ".join(bad))
        for m in self._audit_numbers(answer):
            self.notes.append("numbers not found in cited findings: " + m)
        self._emit("finished", status=status)
        self._outcome_rec = {"status": status, "answer": answer, "progress": self._progress(),
                             "spend": self._spend(), "pivots": len(self.pivot_log), "notes": list(self.notes)}
        return Outcome(status, answer, cites, [t.to_dict() for t in self.tasks.values()],
                       self._spend(), list(self.notes), self._progress_report(), list(self.overlaps))


_RESEARCHER = (
    "You are a careful researcher working on one task of a larger research goal.\n"
    "Use web_search and fetch_url to find evidence. Report findings as lines in the form\n"
    '- <finding in your own words> :: "<exact sentence copied from the source>" [@<source url>]\n'
    "Quotes must be copied exactly from a page you fetched. Never invent findings, quotes or urls. "
    "Prefer papers (arXiv, journals, conference sites) over blogs, and say which kind each source is. "
    "Use at most 8 tool calls, then write your findings even if incomplete. "
    "If you find nothing, say so plainly."
)
_CHECKER = (
    "You check findings against their sources.\n"
    "For each line in your input, fetch_url the source and keep the line only if the quote really "
    "appears there and supports the finding. Reply with the kept lines unchanged, then one line "
    "saying how many were dropped."
)


def research(goal: str, llm: Any, *, supervisor_llm: Any = None, tools: Sequence[Tool] | None = None,
             search: str = "duckduckgo", **options: Any) -> Swarm:
    """A ready-made research swarm: researchers search and read, checkers verify quotes.

    ``llm`` runs the workers; ``supervisor_llm`` (default ``llm``) plans, reviews and writes.
    ``tools`` defaults to ``web_search`` and ``fetch_url``.  Citations are source URLs as ``[@url]``.
    Other options go to :class:`Swarm` (``budget``, ``done_when``, ``max_agents``, ...).
    """
    if tools is None:
        from hoppers.toolchain import SearchTools, WebTools

        tools = SearchTools(search).tools() + WebTools().tools()
    sup = Agent(
        "You supervise a research swarm. Plan small, distinct research tasks, then have a checker verify "
        "the findings before you write. Write the final answer from the checked findings only, keeping "
        "every [@url] citation. Reply exactly as asked.",
        llm=supervisor_llm or llm,
    )
    workers = {"researcher": Agent(_RESEARCHER, llm=llm), "checker": Agent(_CHECKER, llm=llm)}
    options.setdefault("done_when", "every claim in the answer has a [@url] citation from a checked finding")
    options.setdefault("pivot_hints", "switch the kind of source (papers, docs, benchmarks instead of blogs), "
                       "search with different terms or a narrower sub-question, or split the goal differently; "
                       "drop angles whose searches keep returning the same pages")
    return Swarm(goal, workers=workers, supervisor=sup, tools=tools, **options)
