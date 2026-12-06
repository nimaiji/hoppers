"""App runtime: wires agents, tools, queues, and memory into a runnable application."""

from __future__ import annotations

import asyncio
import inspect
import time
import uuid
from contextlib import aclosing
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Callable, Literal, Sequence

from hoppers.core.agent import Agent
from hoppers.core.measure import LLMStep, ToolRun, TurnRecord, extract_tokens
from hoppers.core.message import Message, Prompt, ToolCall
from hoppers.core.prompt import FullHistory, MemoryPolicy, assemble
from hoppers.core.queue import SessionQueue, open_queues
from hoppers.core.session import Session
from hoppers.memory import Memory
from hoppers.guard import Budget, CircuitBreaker
from hoppers.observe import LLMCall, ToolCallInfo, TurnEnd, TurnError, TurnStart, notify
from hoppers.refs import Refs
from hoppers.llm import ChatModel, Reply, calling
from hoppers.tools import Tool, ToolRegistry, ToolResult

_CHANGE_ROLE_NAME = "change_role"

EventKind = Literal["model_output", "tool_result", "role_change", "end"]
EndReason = Literal["no_tool_call", "step_limit", "final_tool"]
Profile = Literal["interactive", "bulk"]

#: Defaults each profile fills in for settings the caller leaves out.
#: ``interactive`` favours the latency of each turn (games, NPCs): one
#: session per call, streamed, nothing held back.  ``bulk`` favours total
#: throughput (research fan-out): more calls in flight and short batch
#: windows, so sessions that arrive together go out together.
PROFILES: dict[str, dict[str, Any]] = {
    # Measured with evals/ (npc-burst, 200 sessions, one role): 16 calls per
    # role left about 30% throughput on the table; gains flatten at 64, where
    # the connection's own max_concurrency (default 64) takes over.
    "interactive": {
        "batch_size": 1,
        "batch_wait": 0.0,
        "concurrency": 64,
        "tool_concurrency": 64,
    },
    "bulk": {
        "batch_size": 32,
        "batch_wait": 0.02,
        "concurrency": 256,
        "tool_concurrency": 256,
    },
}


# ---------------------------------------------------------------------------
# Public result / event types
# ---------------------------------------------------------------------------


@dataclass
class Result:
    """Final outcome of one ``submit`` / ``stream`` turn."""

    session: Session
    response: Message
    reason: EndReason
    record: TurnRecord


@dataclass
class Event:
    """One event emitted by :meth:`App.stream` as a session moves."""

    kind: EventKind
    session_id: str
    data: Any


# ---------------------------------------------------------------------------
# Per-turn bookkeeping
# ---------------------------------------------------------------------------


@dataclass
class _TurnState:
    new_input: str
    future: asyncio.Future[Result]
    step: int = 0
    events: asyncio.Queue[Event | BaseException | None] = field(
        default_factory=asyncio.Queue
    )
    long_term_slice: str = ""
    record: TurnRecord = field(default_factory=TurnRecord)
    decision_start: float | None = None
    last_response: Message | None = None
    # True only for stream(): submit() never reads events, so none are queued.
    streaming: bool = False
    # Long-term memory read, started when the turn is submitted so it runs
    # while the session waits in the queue.
    memory_read: asyncio.Task[str] | None = None
    # Set once the ready() hook has let this turn start.
    ready_checked: bool = False
    # Identity and clocks for observers.
    turn_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    started_at: float = field(default_factory=time.time)
    started_mono: float = field(default_factory=time.monotonic)


def _new_turn(new_input: str, history_len: int, *, streaming: bool) -> _TurnState:
    return _TurnState(
        new_input=new_input,
        future=asyncio.get_running_loop().create_future(),
        record=TurnRecord(history_len_at_start=history_len),
        streaming=streaming,
    )


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------


class App:
    """The loop that moves sessions from queue to queue.

    Parameters
    ----------
    agents:
        Mapping of role name to :class:`~hoppers.core.agent.Agent`.
        One queue is created per role.
    tools:
        Caller-supplied :class:`~hoppers.tools.Tool` objects (see
        :func:`hoppers.tool`).  The built-in ``change_role`` is always
        available.
    memory:
        Optional long-term memory pillar.  Read at the start of a turn;
        written on compaction / end.
    memory_policy:
        Compaction policy.  Defaults to :class:`~hoppers.core.prompt.FullHistory`.
    max_steps:
        Maximum agent LLM calls per turn.  Defaults to ``5``.
    tool_timeout:
        Optional timeout forwarded to :class:`~hoppers.tools.ToolRegistry`.
    refs:
        Optional :class:`~hoppers.refs.Refs`; ``{{scheme:name}}`` in tool
        arguments is expanded before the tool runs.
    queue:
        Queue technology. ``"memory"`` (default) is the in-process aging
        queue. ``"zmq"`` is one ZeroMQ broker shared by every queue this
        app creates. After the broker starts, :attr:`queue_endpoint` is
        the address a remote client passes to :func:`hoppers.connect_queue`.
    queue_address:
        Bind address for ``queue="zmq"``. Defaults to an ephemeral
        ``tcp://127.0.0.1`` port. An error if passed with ``"memory"``.
    batch_size:
        Maximum sessions one LLM call may carry. ``1`` (default) sends
        each session on its own and streams the reply. Above ``1``,
        sessions already waiting on the same agent are sent together
        and the replies come back in matching order.
    batch_wait:
        After the first session of a batch is taken, how long to wait
        for more before calling the model. ``0`` (default) takes only
        what is already queued, so a lone session is not delayed.
    concurrency:
        Maximum model calls (or batches) in flight at once for each role.
        Sessions wait in the role's queue, in priority order, until a slot
        is free.  ``1`` runs one call at a time per role.  Defaults to
        ``64`` (``256`` with ``profile="bulk"``).
    tool_concurrency:
        Maximum sessions running tool steps at once for each role.
        Defaults to ``64`` (``256`` with ``profile="bulk"``).
    profile:
        Fills in ``batch_size``, ``batch_wait``, ``concurrency`` and
        ``tool_concurrency`` when they are left out.  ``"interactive"``
        (default) is tuned for the latency of each turn, ``"bulk"`` for
        throughput.  See :data:`PROFILES`.  Values passed explicitly win.
    change_role:
        Offer the built-in ``change_role`` tool to agents.  Default ``True``.  Set ``False`` when
        sessions never change role, so a call with no tools sends no tool at all.
    ready:
        Dependency hook for out-of-order scheduling.  Called with a session
        when an agent takes it at the start of a turn.  If it returns
        ``False`` the session is parked, without holding a slot, and the
        next session goes instead.  Parked sessions are checked again
        whenever a turn ends or fails, and when the application calls
        :meth:`recheck`.  Use it to let an NPC run ahead as soon as the
        neighbours it depends on have caught up, instead of waiting for a
        global tick.  ``None`` (default) runs every session when taken.
    """

    def __init__(
        self,
        agents: dict[str, Agent],
        tools: Sequence[Tool] = (),
        *,
        memory: Memory | None = None,
        memory_policy: MemoryPolicy | None = None,
        max_steps: int = 5,
        tool_timeout: float | None = None,
        queue: str = "memory",
        queue_address: str | None = None,
        batch_size: int | None = None,
        batch_wait: float | None = None,
        concurrency: int | None = None,
        tool_concurrency: int | None = None,
        profile: Profile = "interactive",
        ready: Callable[[Session], bool] | None = None,
        refs: Refs | None = None,
        observers: Sequence[Any] = (),
        budget: Budget | None = None,
        circuit_breaker: CircuitBreaker | None = None,
        change_role: bool = True,
    ) -> None:
        if profile not in PROFILES:
            known = ", ".join(f"'{n}'" for n in PROFILES)
            raise ValueError(f"Unknown profile {profile!r}. Known profiles: {known}.")
        preset = PROFILES[profile]
        batch_size = preset["batch_size"] if batch_size is None else batch_size
        batch_wait = preset["batch_wait"] if batch_wait is None else batch_wait
        concurrency = preset["concurrency"] if concurrency is None else concurrency
        tool_concurrency = (
            preset["tool_concurrency"] if tool_concurrency is None else tool_concurrency
        )
        if not agents:
            raise ValueError("App requires at least one agent.")
        if max_steps < 1:
            raise ValueError("max_steps must be >= 1.")
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1.")
        if batch_wait < 0:
            raise ValueError("batch_wait must be >= 0.")
        if concurrency < 1:
            raise ValueError("concurrency must be >= 1.")
        if tool_concurrency < 1:
            raise ValueError("tool_concurrency must be >= 1.")

        self._agents = dict(agents)
        self._memory = memory
        self._memory_policy: MemoryPolicy = (
            memory_policy if memory_policy is not None else FullHistory()
        )
        self._max_steps = max_steps
        self._batch_size = batch_size
        self._batch_wait = batch_wait
        self._concurrency = concurrency
        self._tool_concurrency = tool_concurrency
        self.profile: Profile = profile
        self._ready = ready
        # Objects with on_turn_start / on_llm_call / ... hooks (hoppers.observe).
        self.observers: list[Any] = list(observers)
        self.budget = budget
        self._breaker_template = circuit_breaker
        # One breaker state per model connection, created on first use.
        self._breakers: dict[int, CircuitBreaker] = {}
        # Sessions taken at turn start whose ready() check said no yet.
        self._parked: dict[str, Session] = {}
        self._registry = ToolRegistry(tools, timeout=tool_timeout, refs=refs, change_role=change_role)

        # One agent queue + one tool queue per role, all sharing a backend.
        # This lets each role's tool calls run in parallel with other roles'
        # tool calls, mirroring the per-role agent worker structure.
        role_names = list(agents)
        specs = [(f"agent:{role}", role) for role in role_names]
        specs.extend([(f"tools:{role}", f"tool:{role}") for role in role_names])
        opened, self._queue_backend = open_queues(
            queue, specs, address=queue_address
        )
        n = len(role_names)
        self._agent_queues: dict[str, SessionQueue] = dict(
            zip(role_names, opened[:n], strict=True)
        )
        self._tool_queues: dict[str, SessionQueue] = dict(
            zip(role_names, opened[n:], strict=True)
        )
        self.queue_endpoint: str | None = None

        # The tool list sent with every model call.  Built once; the shared
        # connection object is never modified.
        self._tool_list: list[Tool] = self._registry.tools

        self._turns: dict[str, _TurnState] = {}
        self._workers: list[asyncio.Task[None]] = []
        # Model calls and tool steps running right now, so aclose can
        # cancel them.  Per-role busy counts drive the dashboard.
        self._jobs: set[asyncio.Task[None]] = set()
        self._agent_busy: dict[str, int] = {}
        self._started = False
        self._closed = False
        # Attached by hoppers.visualization.server.serve(); None when no
        # dashboard is running.  Workers check this before every hook call.
        self._trace: Any = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def session(
        self,
        id: str,
        *,
        role: str,
        instruction: str,
        priority: float = 0.0,
    ) -> Session:
        """Build a :class:`~hoppers.core.session.Session`.  Does not enqueue it.

        Raises
        ------
        ValueError
            If *role* is not one of the registered agent roles.
        """
        if role not in self._agents:
            raise ValueError(
                f"Unknown role {role!r}. Known roles: {sorted(self._agents)}."
            )
        return Session(id, role=role, instruction=instruction, priority=priority)

    async def submit(self, session: Session, new_input: str) -> Result:
        """Run one turn and wait for the final result."""
        await self._start_turn(session, new_input, streaming=False)
        state = self._turns[session.id]
        try:
            return await state.future
        finally:
            self._turns.pop(session.id, None)

    async def stream(
        self, session: Session, new_input: str
    ) -> AsyncIterator[Event]:
        """Run one turn, yielding events as the session moves."""
        await self._start_turn(session, new_input, streaming=True)
        state = self._turns[session.id]
        try:
            while True:
                item = await state.events.get()
                if item is None:
                    break
                if isinstance(item, BaseException):
                    raise item
                yield item
                if item.kind == "end":
                    break
        finally:
            # Drain any remaining sentinel / wait for the future so the
            # turn is fully settled before we drop the state.
            if not state.future.done():
                try:
                    await state.future
                except BaseException:
                    pass
            self._turns.pop(session.id, None)

    async def change_role(
        self,
        session: Session,
        role: str,
        instruction: str | None = None,
    ) -> None:
        """Application-triggered role change.  The session must be idle.

        Raises
        ------
        RuntimeError
            If the session is currently held by a queue or agent.
        ValueError
            If *role* is not a registered agent role.
        """
        if session.holder is not None:
            raise RuntimeError(
                f"Session {session.id!r} is held by {session.holder!r}; "
                "cannot change role while the session is in flight."
            )
        if role not in self._agents:
            raise ValueError(
                f"Unknown role {role!r}. Known roles: {sorted(self._agents)}."
            )
        session.change_role(role)
        if instruction is not None:
            session.instruction = instruction

    async def recheck(self) -> int:
        """Check parked sessions again; queue those that are now ready.

        Call it after the application changes the state that ``ready``
        looks at.  Hoppers also calls it whenever a turn ends.  Returns the
        number of sessions released.
        """
        if self._ready is None or not self._parked:
            return 0
        released = 0
        for sid, session in list(self._parked.items()):
            if sid not in self._turns:
                # The turn was abandoned while parked.
                del self._parked[sid]
                session.release()
                continue
            if not self._ready(session):
                continue
            del self._parked[sid]
            state = self._turns[sid]
            state.ready_checked = True
            session.release()
            queue = self._agent_queues[session.role]
            await queue.put(session)
            if self._trace is not None:
                self._trace.on_enqueue(session.id, queue.name)
            released += 1
        return released

    @property
    def parked(self) -> list[str]:
        """Ids of sessions waiting on the ``ready`` hook."""
        return list(self._parked)

    async def aclose(self) -> None:
        """Cancel worker tasks and mark the app closed."""
        self._closed = True
        for task in self._workers:
            task.cancel()
        if self._workers:
            await asyncio.gather(*self._workers, return_exceptions=True)
        self._workers.clear()
        jobs = list(self._jobs)
        for task in jobs:
            task.cancel()
        if jobs:
            await asyncio.gather(*jobs, return_exceptions=True)
        self._jobs.clear()
        # Turns still parked on the ready() hook can no longer run.
        for sid, session in list(self._parked.items()):
            state = self._turns.get(sid)
            session.release()
            if state is not None and not state.future.done():
                state.future.set_exception(RuntimeError("App closed while the session was parked."))
                if state.streaming:
                    state.events.put_nowait(None)
        self._parked.clear()

        self._started = False
        all_queues = list(self._agent_queues.values()) + list(self._tool_queues.values())
        for q in all_queues:
            await q.aclose()

    def snapshot(self) -> dict[str, Any]:
        """Return a JSON-safe snapshot of the current runtime state.

        Used by :mod:`hoppers.visualization` to drive the live dashboard.
        Safe to call at any time; reads in-process structures without
        blocking.

        The returned dict contains:

        * ``roles`` – ordered list of agent role names.
        * ``queues`` – mapping of queue name to
          :meth:`~hoppers.core.queue.Queue.inspect` output.
        * ``in_flight_turns`` – number of turns currently in progress.
        * ``trace`` – occupancy and stats from the attached trace, or a
          minimal empty dict when no visualization server is attached.
        """
        roles = list(self._agents.keys())
        queues: dict[str, dict[str, Any]] = {}
        for role in roles:
            queues[f"agent:{role}"] = self._agent_queues[role].inspect()
            queues[f"tools:{role}"] = self._tool_queues[role].inspect()

        trace_data: dict[str, Any]
        if self._trace is not None:
            trace_data = self._trace.to_dict()
        else:
            trace_data = {
                "agent_workers": {},
                "tool_workers": {},
                "moves": [],
                "stats": {"count": 0},
                "completed_turns": 0,
                "failed_turns": 0,
            }

        return {
            "roles": roles,
            "queues": queues,
            "in_flight_turns": len(self._turns),
            "trace": trace_data,
        }

    async def __aenter__(self) -> App:
        await self._ensure_broker()
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    # ------------------------------------------------------------------
    # Turn start
    # ------------------------------------------------------------------

    async def _start_turn(
        self, session: Session, new_input: str, *, streaming: bool
    ) -> None:
        if self._closed:
            raise RuntimeError("App is closed.")
        if session.holder is not None:
            raise RuntimeError(
                f"Session {session.id!r} is already held by {session.holder!r}."
            )
        if session.role not in self._agents:
            raise ValueError(
                f"Unknown role {session.role!r}. Known roles: {sorted(self._agents)}."
            )
        if session.id in self._turns:
            raise RuntimeError(
                f"Session {session.id!r} already has a turn in progress."
            )

        await self._ensure_workers()

        state = _new_turn(
            new_input, history_len=len(session.history), streaming=streaming
        )
        self._turns[session.id] = state
        if self.observers:
            notify(self.observers, "on_turn_start", TurnStart(
                state.turn_id, session.id, session.role, state.started_at))
        if self._memory is not None:
            # Start the long-term memory lookup now, so it overlaps the
            # queue wait instead of delaying the first model call.
            state.memory_read = asyncio.create_task(
                self._read_memory(session, new_input),
                name=f"hoppers-memory-read-{session.id}",
            )

        queue = self._agent_queues[session.role]
        await queue.put(session)
        if self._trace is not None:
            self._trace.on_enqueue(session.id, queue.name)

    async def _ensure_broker(self) -> None:
        """Start the shared queue backend, if this app has one."""
        backend = self._queue_backend
        if backend is None:
            return
        await backend.ensure_serving()
        self.queue_endpoint = backend.endpoint

    def _forget_session(self, session_id: str) -> None:
        """Drop a networked queue's local handle now that the turn is over."""
        backend = self._queue_backend
        if backend is not None:
            backend.forget(session_id)

    async def _ensure_workers(self) -> None:
        await self._ensure_broker()
        if self._started:
            return
        self._started = True
        for role in self._agents:
            self._workers.append(
                asyncio.create_task(
                    self._agent_worker(role), name=f"hoppers-agent-{role}"
                )
            )
            # One tool worker per role — different roles' tool calls now run
            # in parallel with each other, just like their agent calls do.
            self._workers.append(
                asyncio.create_task(
                    self._tool_worker(role), name=f"hoppers-tools-{role}"
                )
            )

    # ------------------------------------------------------------------
    # Agent worker
    # ------------------------------------------------------------------

    def _spawn(
        self, coro: Any, slots: asyncio.Semaphore, name: str
    ) -> None:
        """Run *coro* as a job that frees one of *slots* when it ends."""
        task = asyncio.create_task(coro, name=name)
        self._jobs.add(task)

        def _done(t: asyncio.Task[None]) -> None:
            self._jobs.discard(t)
            slots.release()

        task.add_done_callback(_done)

    async def _agent_worker(self, role: str) -> None:
        """Take sessions off the role's queue and start a model call for each.

        Up to ``concurrency`` calls (or batches) run at once.  A slot is
        claimed *before* taking from the queue, so while every slot is busy
        sessions keep waiting in the queue and its priority order still
        decides who goes next.
        """
        queue = self._agent_queues[role]
        slots = asyncio.Semaphore(self._concurrency)

        while not self._closed:
            try:
                await slots.acquire()
            except asyncio.CancelledError:
                break
            try:
                picked = await self._collect_batch(queue, role)
            except asyncio.CancelledError:
                slots.release()
                break

            ready: list[tuple[Session, _TurnState, float]] = []
            for session, queue_wait in picked:
                state = self._turns.get(session.id)
                if state is None:
                    # Orphan session (turn already cleaned up); release and drop.
                    session.release()
                    continue
                if self._ready is not None and not state.ready_checked:
                    if not self._ready(session):
                        # Not ready: park it without holding a slot.
                        session.release()
                        session.acquire(f"parked:{role}")
                        self._parked[session.id] = session
                        continue
                    state.ready_checked = True
                ready.append((session, state, queue_wait))
            if not ready:
                slots.release()
                continue

            self._spawn(
                self._run_agent_job(role, ready), slots, f"hoppers-call-{role}"
            )

    async def _run_agent_job(
        self, role: str, ready: list[tuple[Session, _TurnState, float]]
    ) -> None:
        """One model call (or one batch) for sessions already taken off the queue."""
        agent = self._agents[role]
        llm = agent.llm
        self._agent_busy[role] = self._agent_busy.get(role, 0) + 1
        if self._trace is not None:
            self._trace.on_agent_start(role, [s.id for s, _, _ in ready])
        try:
            if len(ready) == 1:
                session, state, queue_wait = ready[0]
                await self._handle_agent_step(
                    role, agent, llm, session, state, queue_wait
                )
            else:
                await self._handle_agent_batch(role, agent, llm, ready)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            for session, state, _wait in ready:
                if not state.future.done():
                    await self._fail_turn(session, state, exc)
        finally:
            self._agent_busy[role] -= 1
            if self._trace is not None and self._agent_busy[role] == 0:
                self._trace.on_agent_idle(role)

    async def _collect_batch(
        self, queue: SessionQueue, consumer: str
    ) -> list[tuple[Session, float]]:
        """Take one session, then any others already waiting, up to the batch size.

        ``batch_wait`` holds the call open so later arrivals can join.
        A zero wait returns as soon as the queue is empty.
        """
        first = await queue.get_with_wait(consumer)
        batch = [first]
        if self._batch_size <= 1:
            return batch

        deadline = time.monotonic() + self._batch_wait
        while len(batch) < self._batch_size:
            nxt = await queue.try_get(consumer)
            if nxt is not None:
                batch.append(nxt)
                continue
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            # Poll instead of cancelling a blocking get. Cancelling a
            # ZeroMQ get can drop the session the broker already handed off.
            await asyncio.sleep(min(0.005, remaining))
        return batch

    def _breaker_for(self, llm: ChatModel) -> CircuitBreaker | None:
        if self._breaker_template is None:
            return None
        key = id(llm)
        if key not in self._breakers:
            self._breakers[key] = self._breaker_template.clone()
        return self._breakers[key]

    def _before_call(self, llm: ChatModel, session_id: str) -> None:
        """Refuse a model call when a budget is spent or the circuit is open."""
        if self.budget is not None:
            self.budget.check(session_id)
        breaker = self._breaker_for(llm)
        if breaker is not None:
            breaker.before_call(getattr(llm, "model", ""))

    def _call_failed(self, llm: ChatModel, exc: BaseException) -> None:
        breaker = self._breaker_for(llm)
        if breaker is not None:
            breaker.failure(exc)

    async def _prepare_prompt(
        self, agent: Agent, session: Session, state: _TurnState
    ) -> Prompt:
        """Advance the step counter, read memory on step 1, and assemble."""
        state.step += 1
        if state.decision_start is None:
            state.decision_start = time.monotonic()

        if state.step == 1 and self._memory is not None:
            if state.memory_read is not None:
                state.long_term_slice = await state.memory_read
            else:
                state.long_term_slice = await self._read_memory(
                    session, state.new_input
                )

        # First step includes new_input; later steps pass "" because the
        # user message is already in history.
        new_input_for_prompt = state.new_input if state.step == 1 else ""
        return assemble(
            agent,
            session,
            new_input_for_prompt,
            long_term_slice=state.long_term_slice,
            # Later steps: the turn's user message is already in history at
            # this index; the memory slice stays attached to it.
            turn_start=state.record.history_len_at_start,
        )

    async def _read_memory(self, session: Session, query: str) -> str:
        assert self._memory is not None
        return await self._memory.read(session, query)

    async def _handle_agent_step(
        self,
        role: str,
        agent: Agent,
        llm: ChatModel,
        session: Session,
        state: _TurnState,
        queue_wait: float,
        batch_size: int = 1,
    ) -> None:
        self._before_call(llm, session.id)
        prompt = await self._prepare_prompt(agent, session, state)

        # Stream the LLM. A batch of one keeps this path so callers still
        # see tokens as they arrive.
        call_start = time.monotonic()
        first_token_at: float | None = None
        reply: Reply | None = None

        # The call context lets the adapter send a per-session cache key or
        # affinity header (ChatModel cache_key / affinity_header).
        # aclosing() releases the connection and its concurrency slot as soon
        # as the step ends, even when it ends early with an error.
        try:
            with calling(session.id, role):
                async with aclosing(llm.stream(prompt, self._tool_list)) as stream:
                    async for chunk in stream:
                        if first_token_at is None:
                            first_token_at = time.monotonic()
                        if chunk.reply is not None:
                            reply = chunk.reply
                        if chunk.text and state.streaming:
                            await self._emit(
                                state,
                                Event(
                                    kind="model_output",
                                    session_id=session.id,
                                    data=chunk.text,
                                ),
                            )
        except Exception as exc:  # noqa: BLE001
            self._call_failed(llm, exc)
            raise
        if reply is None:
            raise RuntimeError(f"{llm!r} ended its stream without a reply.")

        call_end = time.monotonic()
        if first_token_at is None:
            first_token_at = call_end

        await self._apply_model_response(
            role,
            session,
            state,
            reply,
            queue_wait=queue_wait,
            call_start=call_start,
            first_token_at=first_token_at,
            call_end=call_end,
            batch_size=batch_size,
        )

    async def _handle_agent_batch(
        self,
        role: str,
        agent: Agent,
        llm: ChatModel,
        ready: list[tuple[Session, _TurnState, float]],
    ) -> None:
        """Send every ready session in one batch call and apply each reply.

        When the model has no batch endpoint of its own (the default
        :meth:`ChatModel.batch` just sends the requests side by side), each
        session gets its own streamed call instead.  Replies are applied as
        each one finishes, so a slow reply does not hold up the others and
        tokens still stream.  Servers such as vLLM and SGLang batch the
        concurrent requests on their side.
        """
        if type(llm).batch is ChatModel.batch:
            outcomes = await asyncio.gather(
                *[
                    self._handle_agent_step(
                        role, agent, llm, session, state, wait, batch_size=len(ready)
                    )
                    for session, state, wait in ready
                ],
                return_exceptions=True,
            )
            for (session, state, _wait), outcome in zip(ready, outcomes, strict=True):
                if isinstance(outcome, asyncio.CancelledError):
                    raise outcome
                if isinstance(outcome, BaseException) and not state.future.done():
                    await self._fail_turn(session, state, outcome)
            return

        allowed: list[tuple[Session, _TurnState, float]] = []
        for item in ready:
            try:
                self._before_call(llm, item[0].id)
            except Exception as exc:  # noqa: BLE001
                await self._fail_turn(item[0], item[1], exc)
                continue
            allowed.append(item)
        ready = allowed
        if not ready:
            return

        prepared: list[tuple[Session, _TurnState, float, Prompt]] = []
        prompts = await asyncio.gather(
            *[
                self._prepare_prompt(agent, session, state)
                for session, state, _wait in ready
            ],
            return_exceptions=True,
        )
        for item, prompt in zip(ready, prompts, strict=True):
            session, state, queue_wait = item
            if isinstance(prompt, BaseException):
                await self._fail_turn(session, state, prompt)
                continue
            prepared.append((session, state, queue_wait, prompt))
        if not prepared:
            return

        call_start = time.monotonic()
        try:
            results = await llm.batch(
                [prompt for _s, _st, _w, prompt in prepared],
                self._tool_list,
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            self._call_failed(llm, exc)
            for session, state, _wait, _messages in prepared:
                await self._fail_turn(session, state, exc)
            return
        call_end = time.monotonic()

        if len(results) != len(prepared):
            exc = RuntimeError(
                f"LLM batch returned {len(results)} replies for {len(prepared)} sessions."
            )
            for session, state, _wait, _messages in prepared:
                await self._fail_turn(session, state, exc)
            return

        for (session, state, queue_wait, _messages), result in zip(
            prepared, results, strict=True
        ):
            if isinstance(result, BaseException):
                self._call_failed(llm, result)
                await self._fail_turn(session, state, result)
                continue
            if not isinstance(result, Reply):
                await self._fail_turn(
                    session,
                    state,
                    TypeError(
                        f"LLM batch returned {type(result).__name__}, expected a Reply."
                    ),
                )
                continue
            response = result
            text = response.content
            if text:
                await self._emit(
                    state,
                    Event(kind="model_output", session_id=session.id, data=text),
                )
            await self._apply_model_response(
                role,
                session,
                state,
                response,
                queue_wait=queue_wait,
                call_start=call_start,
                first_token_at=call_end,
                call_end=call_end,
                batch_size=len(prepared),
            )

    async def _apply_model_response(
        self,
        role: str,
        session: Session,
        state: _TurnState,
        response: Reply,
        *,
        queue_wait: float,
        call_start: float,
        first_token_at: float,
        call_end: float,
        batch_size: int,
    ) -> None:
        """Record the reply, then route the session to tools or end the turn."""
        prompt_tokens, cached_tokens = extract_tokens(response)
        usage = getattr(response, "usage", None)
        output_tokens = getattr(usage, "output_tokens", None)
        step = LLMStep(
            queue_wait=queue_wait,
            time_to_first_output=first_token_at - call_start,
            duration=call_end - call_start,
            prompt_tokens=prompt_tokens,
            cached_tokens=cached_tokens,
            batch_size=batch_size,
            output_tokens=output_tokens,
        )
        state.record.llm_steps.append(step)
        if self.observers or self.budget is not None:
            call = LLMCall(
                state.turn_id, session.id, role, getattr(self._agents[role].llm, "model", ""),
                state.step, time.time() - step.duration, step.duration,
                step.time_to_first_output, queue_wait, batch_size,
                prompt_tokens, cached_tokens, output_tokens)
            if self.budget is not None:
                self.budget.record(call)
            notify(self.observers, "on_llm_call", call)
        breaker = self._breaker_for(self._agents[role].llm)
        if breaker is not None:
            breaker.success()

        msg = response.message
        state.last_response = msg

        if state.step == 1 and state.new_input:
            session.history.append(Message(author="user", content=state.new_input))
        session.history.append(msg)

        tool_calls = msg.tool_calls
        under_limit = state.step < self._max_steps

        if tool_calls and under_limit:
            session.release()
            # Route to this role's dedicated tool queue so tool calls across
            # different roles execute in parallel.
            await self._tool_queues[role].put(session)
            if self._trace is not None:
                self._trace.on_route_to_tools(session.id, role)
            return

        if tool_calls:
            # Keep history valid: every tool call needs a matching tool message.
            for tc in tool_calls:
                session.history.append(
                    Message(
                        author="tool",
                        content="Not run: the step limit for this turn was reached.",
                        tool_call_id=tc.id if tc.id else None,
                        failed=True,
                    )
                )

        reason: EndReason = (
            "step_limit" if tool_calls and not under_limit else "no_tool_call"
        )
        await self._end_turn(session, state, msg, reason)

    # ------------------------------------------------------------------
    # Tool worker  (one per role — runs in parallel with other roles)
    # ------------------------------------------------------------------

    async def _tool_worker(self, role: str) -> None:
        """Dedicated tool worker for *role*.

        Each role has its own tool queue and worker, so different roles'
        tools run in parallel.  Within a role, up to ``tool_concurrency``
        sessions run their tool steps at once, so one slow tool does not
        hold up every other session of that role.
        """
        queue = self._tool_queues[role]
        slots = asyncio.Semaphore(self._tool_concurrency)
        while not self._closed:
            try:
                await slots.acquire()
            except asyncio.CancelledError:
                break
            try:
                session, queue_wait = await queue.get_with_wait(f"tool:{role}")
            except asyncio.CancelledError:
                slots.release()
                break

            state = self._turns.get(session.id)
            if state is None:
                session.release()
                slots.release()
                continue

            self._spawn(
                self._run_tool_job(role, session, state, queue_wait),
                slots,
                f"hoppers-tool-{role}",
            )

    async def _run_tool_job(
        self, role: str, session: Session, state: _TurnState, queue_wait: float
    ) -> None:
        if self._trace is not None:
            _tool_names = (
                [tc.name for tc in state.last_response.tool_calls]
                if state.last_response is not None
                else []
            )
            self._trace.on_tool_take(role, session.id, _tool_names)

        try:
            await self._handle_tool_step(session, state, queue_wait)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            await self._fail_turn(session, state, exc)

    async def _invoke_tool(
        self,
        tool_call: ToolCall,
        session: Session,
    ) -> tuple[ToolResult, str, str, float]:
        """Run one tool call and return ``(result, name, call_id, latency)``.

        Designed to be called concurrently via ``asyncio.gather`` so that
        multiple tool calls in a single LLM response execute in parallel.
        """
        name    = tool_call.name
        call_id = tool_call.id or ""
        args    = tool_call.args

        if name == _CHANGE_ROLE_NAME and args.get("role") not in self._agents:
            result = ToolResult(
                name=name,
                tool_call_id=call_id or None,
                content=(
                    f"Unknown role {args.get('role')!r}. "
                    f"Known roles: {sorted(self._agents)}."
                ),
                failed=True,
            )
            return result, name, call_id, 0.0

        t0     = time.monotonic()
        result = await self._registry.run(tool_call, session)
        return result, name, call_id, time.monotonic() - t0

    async def _handle_tool_step(
        self,
        session: Session,
        state: _TurnState,
        queue_wait: float,
    ) -> None:
        response = state.last_response
        if response is None or not response.tool_calls:
            # Nothing to run; bounce back to the agent.
            session.release()
            await self._agent_queues[session.role].put(session)
            if self._trace is not None:
                self._trace.on_tool_bounce(session.role, session.id)
            return

        tool_calls = list(response.tool_calls)
        n = len(tool_calls)
        # Split queue wait evenly so TurnRecord.queue_wait still reflects wall time.
        per_wait = queue_wait / n if n else 0.0

        # Capture role before any tool mutates it (change_role may run first
        # since it has no await and therefore completes synchronously).
        initial_role = session.role
        old_role = session.role

        # Run all tool calls for this response concurrently.
        # Tools with asyncio.sleep latency overlap with each other: a 3-tool
        # response that each take 350 ms now takes ~350 ms, not ~1050 ms.
        outcomes: list[tuple[ToolResult, str, str, float]] = list(
            await asyncio.gather(
                *[self._invoke_tool(tc, session) for tc in tool_calls]
            )
        )

        # Emit events in the original call order (deterministic output).
        for (result, name, call_id, latency), tc in zip(outcomes, tool_calls):
            if (
                name == _CHANGE_ROLE_NAME
                and not result.failed
                and session.role != old_role
            ):
                state.record.role_changes += 1
                await self._emit(
                    state,
                    Event(
                        kind="role_change",
                        session_id=session.id,
                        data={"from": old_role, "to": session.role},
                    ),
                )
                old_role = session.role  # update in case of multiple role changes

            state.record.tool_runs.append(
                ToolRun(name=name, queue_wait=per_wait, latency=latency, failed=result.failed)
            )
            if self.observers:
                notify(self.observers, "on_tool_call", ToolCallInfo(
                    state.turn_id, session.id, initial_role, name,
                    time.time() - latency, latency, per_wait, result.failed, tc.args))
            await self._emit(
                state,
                Event(kind="tool_result", session_id=session.id, data=result),
            )
            session.history.append(
                Message(
                    author="tool",
                    content=result.content,
                    tool_call_id=call_id if call_id else None,
                    failed=result.failed,
                )
            )

        # A final tool ends the turn without another model call.
        final_names = self._agents[initial_role].final_tools
        if (
            final_names
            and session.role == initial_role
            and all(not r.failed for r, *_ in outcomes)
            and any(name in final_names for _, name, _, _ in outcomes)
        ):
            last = next(r for r, name, _, _ in reversed(outcomes) if name in final_names)
            if self._trace is not None:
                self._trace.on_tool_done(initial_role, session.id, initial_role)
            await self._end_turn(
                session, state, Message(author="agent", content=last.content), "final_tool"
            )
            return

        # Route back to the (possibly new) role's agent queue.
        final_role = session.role
        if self._trace is not None:
            self._trace.on_tool_done(initial_role, session.id, final_role)
        session.release()
        await self._agent_queues[final_role].put(session)

    # ------------------------------------------------------------------
    # End / fail helpers
    # ------------------------------------------------------------------

    async def _end_turn(
        self,
        session: Session,
        state: _TurnState,
        response: Message,
        reason: EndReason,
    ) -> None:
        if state.decision_start is not None:
            state.record.time_to_decision = (
                time.monotonic() - state.decision_start
            )

        summary = self._memory_policy.compact(session)
        if inspect.isawaitable(summary):
            summary = await summary
        if summary is not None and self._memory is not None:
            await self._memory.write(session, summary)

        if self._trace is not None:
            self._trace.on_turn_complete(session.id, state.record)
        if self.observers:
            notify(self.observers, "on_turn_end", TurnEnd(
                state.turn_id, session.id, session.role, reason, state.started_at,
                time.monotonic() - state.started_mono, state.record))
        session.release()
        self._forget_session(session.id)

        result = Result(
            session=session,
            response=response,
            reason=reason,
            record=state.record,
        )
        if state.streaming:
            await self._emit(
                state,
                Event(kind="end", session_id=session.id, data=result),
            )
            await state.events.put(None)
        if not state.future.done():
            state.future.set_result(result)
        if self._parked:
            await self.recheck()

    async def _fail_turn(
        self,
        session: Session,
        state: _TurnState,
        exc: BaseException,
    ) -> None:
        if self._trace is not None:
            self._trace.on_turn_fail(session.id)
        if self.observers:
            notify(self.observers, "on_turn_error", TurnError(
                state.turn_id, session.id, session.role, state.started_at,
                time.monotonic() - state.started_mono, exc))
        try:
            session.release()
        except Exception:  # noqa: BLE001
            pass
        self._forget_session(session.id)
        if state.memory_read is not None and not state.memory_read.done():
            state.memory_read.cancel()
        if state.streaming:
            await state.events.put(exc)
            await state.events.put(None)
        if not state.future.done():
            state.future.set_exception(exc)
        if self._parked:
            await self.recheck()

    async def _emit(self, state: _TurnState, event: Event) -> None:
        if state.streaming:
            state.events.put_nowait(event)
