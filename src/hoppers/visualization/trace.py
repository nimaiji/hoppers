"""Trace: collects runtime events from App for the live visualization.

``Trace`` is attached to an :class:`~hoppers.core.app.App` instance by
:func:`~hoppers.visualization.server.serve`.  Workers call its methods behind
``if self._trace is not None`` guards, so there is zero overhead when no
visualization server is running.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from hoppers.core.measure import TurnRecord


# ---------------------------------------------------------------------------
# Internal worker state helpers
# ---------------------------------------------------------------------------


@dataclass
class _AgentWorkerState:
    session_ids: list[str] = field(default_factory=list)
    since: float | None = None        # monotonic timestamp when it became busy
    batch_size: int = 0


@dataclass
class _ToolWorkerState:
    session_id: str | None = None
    since: float | None = None        # monotonic timestamp when it became busy
    tools_running: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Trace
# ---------------------------------------------------------------------------


class Trace:
    """Lightweight event sink for the visualization dashboard.

    Keeps three buckets:

    * **Worker occupancy** – which agent and tool workers are busy, since
      when, and what they are working on.
    * **Move ring** – the last :attr:`MAX_MOVES` session movements, used to
      drive the animated hops in the browser.
    * **Turn records** – the last :attr:`MAX_RECORDS` completed
      :class:`~hoppers.core.measure.TurnRecord` objects, from which rolling
      statistics are computed.

    All methods are synchronous and free of I/O.  Every call that mutates
    state is dispatched from the asyncio event loop, so no locking is needed.
    """

    MAX_MOVES: int = 400
    MAX_RECORDS: int = 500

    def __init__(self) -> None:
        self._epoch: float = time.monotonic()
        self._agent_workers: dict[str, _AgentWorkerState] = {}
        self._tool_workers: dict[str, _ToolWorkerState] = {}
        self._moves: deque[dict[str, Any]] = deque(maxlen=self.MAX_MOVES)
        self._records: list[Any] = []          # list[TurnRecord]
        self._completed_turns: int = 0
        self._failed_turns: int = 0

    # ------------------------------------------------------------------
    # Event hooks (called from App workers)
    # ------------------------------------------------------------------

    def on_enqueue(self, session_id: str, queue_name: str) -> None:
        """Session was submitted to an agent queue for the first time."""
        self._move(session_id, "submit", queue_name)

    def on_agent_start(self, role: str, session_ids: list[str]) -> None:
        """Agent worker for *role* dequeued a batch of sessions."""
        ws = self._agent_workers.setdefault(role, _AgentWorkerState())
        ws.session_ids = list(session_ids)
        ws.since = time.monotonic()
        ws.batch_size = len(session_ids)
        for sid in session_ids:
            self._move(sid, f"agent:{role}", f"@agent:{role}")

    def on_agent_idle(self, role: str) -> None:
        """Agent worker for *role* finished its batch and is now waiting."""
        ws = self._agent_workers.get(role)
        if ws is not None:
            ws.session_ids = []
            ws.since = None
            ws.batch_size = 0

    def on_route_to_tools(self, session_id: str, role: str) -> None:
        """Agent worker decided the session needs tool execution."""
        self._move(session_id, f"@agent:{role}", f"tools:{role}")

    def on_tool_take(self, role: str, session_id: str, tool_names: list[str]) -> None:
        """Tool worker for *role* picked up *session_id* from the tool queue."""
        ws = self._tool_workers.setdefault(role, _ToolWorkerState())
        ws.session_id = session_id
        ws.since = time.monotonic()
        ws.tools_running = list(tool_names)
        self._move(session_id, f"tools:{role}", f"@tool:{role}")

    def on_tool_done(self, role: str, session_id: str, next_role: str) -> None:
        """Tool worker finished and is routing the session back to an agent queue."""
        ws = self._tool_workers.get(role)
        if ws is not None:
            ws.session_id = None
            ws.since = None
            ws.tools_running = []
        self._move(session_id, f"@tool:{role}", f"agent:{next_role}")

    def on_tool_bounce(self, role: str, session_id: str) -> None:
        """Tool worker found nothing to run; session bounced back to agent queue."""
        ws = self._tool_workers.get(role)
        if ws is not None:
            ws.session_id = None
            ws.since = None
            ws.tools_running = []
        self._move(session_id, f"tools:{role}", f"agent:{role}")

    def on_turn_complete(self, session_id: str, record: "TurnRecord") -> None:
        """A turn finished successfully."""
        self._records.append(record)
        if len(self._records) > self.MAX_RECORDS:
            self._records = self._records[-self.MAX_RECORDS :]
        self._completed_turns += 1
        self._move(session_id, "@agent:?", "end")

    def on_turn_fail(self, session_id: str) -> None:
        """A turn failed with an exception."""
        self._failed_turns += 1
        self._move(session_id, "?", "fail")

    # ------------------------------------------------------------------
    # Snapshot
    # ------------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        """Serialise the current trace state to a JSON-safe dict."""
        now = time.monotonic()

        agent_workers: dict[str, Any] = {}
        for role, ws in self._agent_workers.items():
            agent_workers[role] = {
                "session_ids": ws.session_ids,
                "busy": bool(ws.session_ids),
                "since_seconds": round(now - ws.since, 3) if ws.since is not None else None,
                "batch_size": ws.batch_size,
            }

        tool_workers: dict[str, Any] = {}
        for role, ws in self._tool_workers.items():
            tool_workers[role] = {
                "session_id": ws.session_id,
                "busy": ws.session_id is not None,
                "since_seconds": round(now - ws.since, 3) if ws.since is not None else None,
                "tools_running": ws.tools_running,
            }

        return {
            "agent_workers": agent_workers,
            "tool_workers": tool_workers,
            "moves": list(self._moves),
            "stats": self._compute_stats(),
            "completed_turns": self._completed_turns,
            "failed_turns": self._failed_turns,
        }

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _move(self, session_id: str, from_node: str, to_node: str) -> None:
        self._moves.append(
            {
                "session_id": session_id,
                "from": from_node,
                "to": to_node,
                "ts": round(time.monotonic() - self._epoch, 4),
            }
        )

    def _compute_stats(self) -> dict[str, Any]:
        records = self._records
        if not records:
            return {
                "count": 0,
                "avg_queue_wait_ms": None,
                "avg_ttfo_ms": None,
                "avg_time_to_decision_ms": None,
                "avg_prompt_tokens": None,
                "avg_cached_tokens": None,
                "cache_hit_pct": None,
                "tool_latency_by_name_ms": {},
                "total_role_changes": 0,
            }

        qw = [r.queue_wait * 1000 for r in records]
        ttfo_vals: list[float] = []
        for r in records:
            for step in r.llm_steps:
                ttfo_vals.append(step.time_to_first_output * 1000)

        td = [r.time_to_decision * 1000 for r in records if r.time_to_decision is not None]
        pt = [r.prompt_tokens for r in records if r.prompt_tokens is not None]
        ct = [r.cached_tokens for r in records if r.cached_tokens is not None]

        tool_lat: dict[str, list[float]] = {}
        total_rc = 0
        for r in records:
            total_rc += r.role_changes
            for tr in r.tool_runs:
                tool_lat.setdefault(tr.name, []).append(tr.latency * 1000)

        avg_pt = sum(pt) / len(pt) if pt else None
        avg_ct = sum(ct) / len(ct) if ct else None
        cache_pct: float | None = None
        if avg_pt and avg_ct is not None and avg_pt > 0:
            cache_pct = round(avg_ct / avg_pt * 100, 1)

        return {
            "count": len(records),
            "avg_queue_wait_ms": round(sum(qw) / len(qw), 2) if qw else None,
            "avg_ttfo_ms": round(sum(ttfo_vals) / len(ttfo_vals), 2) if ttfo_vals else None,
            "avg_time_to_decision_ms": round(sum(td) / len(td), 2) if td else None,
            "avg_prompt_tokens": round(avg_pt, 1) if avg_pt is not None else None,
            "avg_cached_tokens": round(avg_ct, 1) if avg_ct is not None else None,
            "cache_hit_pct": cache_pct,
            "tool_latency_by_name_ms": {
                k: round(sum(v) / len(v), 2) for k, v in tool_lat.items()
            },
            "total_role_changes": total_rc,
        }
