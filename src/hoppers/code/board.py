"""A shared task board several agents can pull work from."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from hoppers.tools import Tool

STATUSES = ("todo", "claimed", "done", "blocked")


class BoardError(Exception):
    """A board operation was refused (already claimed, unmet dependency, ...)."""


class CheckFailed(BoardError):
    """``complete`` was refused because the verification check did not pass."""

    def __init__(self, task_id: int, output: str, failures: int) -> None:
        super().__init__(f"task #{task_id} is not done: the check failed (attempt {failures}). Fix the problems, then complete it again.\n{output}")
        self.task_id, self.output, self.failures = task_id, output, failures


@dataclass
class BoardTask:
    id: int
    title: str
    description: str = ""
    status: str = "todo"
    assignee: str = ""
    priority: int = 0
    depends_on: tuple[int, ...] = ()
    result: str = ""
    lease_until: float = 0.0
    created: float = 0.0
    updated: float = 0.0
    check: str = ""
    failures: int = 0

    def line(self) -> str:
        who = f" @{self.assignee}" if self.assignee else ""
        who += f" (failed checks: {self.failures})" if self.failures else ""
        dep = f" after {','.join(map(str, self.depends_on))}" if self.depends_on else ""
        return f"#{self.id} [{self.status}] p{self.priority} {self.title}{who}{dep}"


class TaskBoard:
    """A task board backed by SQLite, safe for threads and, with a file, processes.

    Agents ``claim`` a task (atomically: two agents can never get the same
    one), work on it, then ``complete`` it.  A claim is a lease: if the agent
    vanishes, the task becomes claimable again after ``lease_seconds``.  A
    task with ``depends_on`` is only claimable once those are done.

    Parameters
    ----------
    path:
        SQLite file.  ``None`` keeps the board in memory (one process).
    lease_seconds:
        How long a claim lasts before it can be taken over.  ``heartbeat``
        (or any tool call by the owner) renews it.
    """

    def __init__(self, path: str | Path | None = None, *, lease_seconds: float = 900.0) -> None:
        self.path = str(path) if path else ":memory:"
        self.lease_seconds = lease_seconds
        self._lock = threading.RLock()
        self._db = sqlite3.connect(self.path, check_same_thread=False, isolation_level=None, timeout=30)
        self._db.row_factory = sqlite3.Row
        if path:
            self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS tasks ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, title TEXT NOT NULL, description TEXT NOT NULL DEFAULT '', "
            "status TEXT NOT NULL DEFAULT 'todo', assignee TEXT NOT NULL DEFAULT '', priority INTEGER NOT NULL DEFAULT 0, "
            "depends_on TEXT NOT NULL DEFAULT '[]', result TEXT NOT NULL DEFAULT '', lease_until REAL NOT NULL DEFAULT 0, "
            "created REAL NOT NULL, updated REAL NOT NULL, check_cmd TEXT NOT NULL DEFAULT '', failures INTEGER NOT NULL DEFAULT 0)"
        )
        cols = {r["name"] for r in self._db.execute("PRAGMA table_info(tasks)")}
        if "check_cmd" not in cols:  # board file made by an older version
            self._db.execute("ALTER TABLE tasks ADD COLUMN check_cmd TEXT NOT NULL DEFAULT ''")
            self._db.execute("ALTER TABLE tasks ADD COLUMN failures INTEGER NOT NULL DEFAULT 0")

    def close(self) -> None:
        self._db.close()

    # -- python API -----------------------------------------------------

    def add(self, title: str, description: str = "", *, priority: int = 0, depends_on: list[int] | tuple[int, ...] = (), check: str = "") -> BoardTask:
        if not title.strip():
            raise BoardError("a task needs a title")
        now = time.time()
        with self._lock:
            for d in depends_on:
                if self._row(d) is None:
                    raise BoardError(f"dependency #{d} does not exist")
            cur = self._db.execute(
                "INSERT INTO tasks (title, description, priority, depends_on, created, updated, check_cmd) VALUES (?,?,?,?,?,?,?)",
                (title.strip(), description, priority, json.dumps(list(depends_on)), now, now, check),
            )
            return self.get(int(cur.lastrowid))

    def get(self, id: int) -> BoardTask:
        row = self._row(id)
        if row is None:
            raise BoardError(f"no task #{id}")
        return _task(row)

    def list(self, status: str | None = None, assignee: str | None = None) -> list[BoardTask]:
        q, args = "SELECT * FROM tasks", []
        where = []
        if status:
            where.append("status = ?")
            args.append(status)
        if assignee:
            where.append("assignee = ?")
            args.append(assignee)
        if where:
            q += " WHERE " + " AND ".join(where)
        with self._lock:
            rows = self._db.execute(q + " ORDER BY priority DESC, id", args).fetchall()
        return [_task(r) for r in rows]

    def claim(self, agent: str, id: int | None = None) -> BoardTask | None:
        """Take a specific task, or the best available one.  ``None`` if nothing is claimable."""
        now = time.time()
        with self._lock:
            self._db.execute("BEGIN IMMEDIATE")
            try:
                done = {r["id"] for r in self._db.execute("SELECT id FROM tasks WHERE status='done'")}
                if id is not None:
                    row = self._row(id)
                    if row is None:
                        raise BoardError(f"no task #{id}")
                    if not _claimable(row, done, now):
                        raise BoardError(f"task #{id} is not claimable ({_why(row, done, now)})")
                    candidates = [row]
                else:
                    rows = self._db.execute(
                        "SELECT * FROM tasks WHERE status IN ('todo','claimed') ORDER BY priority DESC, id"
                    ).fetchall()
                    candidates = [r for r in rows if _claimable(r, done, now)]
                if not candidates:
                    self._db.execute("COMMIT")
                    return None
                pick = candidates[0]
                self._db.execute(
                    "UPDATE tasks SET status='claimed', assignee=?, lease_until=?, updated=? WHERE id=?",
                    (agent, now + self.lease_seconds, now, pick["id"]),
                )
                self._db.execute("COMMIT")
            except BaseException:
                self._db.execute("ROLLBACK")
                raise
            return self.get(pick["id"])

    def _own(self, id: int, agent: str) -> sqlite3.Row:
        row = self._row(id)
        if row is None:
            raise BoardError(f"no task #{id}")
        if row["status"] != "claimed" or row["assignee"] != agent:
            raise BoardError(f"task #{id} is not claimed by {agent}")
        return row

    def complete(self, agent: str, id: int, result: str = "", *, check: Any = None, cwd: Any = None) -> BoardTask:
        """Mark done.  With *check* (a ``CommandCheck`` or any ``(task, cwd) -> CheckResult`` callable) the
        task only counts as done if the check passes; otherwise :class:`CheckFailed` is raised and the task stays claimed."""
        with self._lock:
            self._own(id, agent)
        if check is not None:
            res = check(self.get(id), cwd)  # runs outside the lock: checks can be slow
            if not res.ok:
                with self._lock:
                    n = self._row(id)["failures"] + 1
                    self._set(id, failures=n, result=res.output[-2000:], lease_until=time.time() + self.lease_seconds)
                raise CheckFailed(id, res.output, n)
        with self._lock:
            self._own(id, agent)
            self._set(id, status="done", result=result, lease_until=0)
            return self.get(id)

    def release(self, agent: str, id: int, note: str = "") -> BoardTask:
        with self._lock:
            self._own(id, agent)
            self._set(id, status="todo", assignee="", lease_until=0, result=note)
            return self.get(id)

    def reopen(self, id: int, note: str = "") -> BoardTask:
        """Send a task back to ``todo`` with a note (a rejected review, a merge conflict).  Counts as a failed attempt."""
        with self._lock:
            row = self._row(id)
            if row is None:
                raise BoardError(f"no task #{id}")
            self._set(id, status="todo", assignee="", lease_until=0, result=note, failures=row["failures"] + 1)
            return self.get(id)

    def block(self, agent: str, id: int, reason: str) -> BoardTask:
        with self._lock:
            self._own(id, agent)
            self._set(id, status="blocked", result=reason, lease_until=0)
            return self.get(id)

    def unblock(self, id: int) -> BoardTask:
        with self._lock:
            self._set(id, status="todo", assignee="", result="")
            return self.get(id)

    def heartbeat(self, agent: str, id: int) -> BoardTask:
        with self._lock:
            self._own(id, agent)
            self._set(id, lease_until=time.time() + self.lease_seconds)
            return self.get(id)

    def recover(self) -> int:
        """After a crash: put every claimed task back to ``todo`` (keeping its notes) so a new run can pick it up.
        Do not call this while workers are still running.  Returns how many tasks were reset."""
        with self._lock:
            rows = self._db.execute("SELECT id, result FROM tasks WHERE status='claimed'").fetchall()
            for r in rows:
                self._set(r["id"], status="todo", assignee="", lease_until=0)
        return len(rows)

    def report(self) -> str:
        """A markdown summary of the board: counts, then each task with its outcome."""
        tasks = self.list()
        by: dict[str, int] = {}
        for t in tasks:
            by[t.status] = by.get(t.status, 0) + 1
        lines = ["# Task report", "", ", ".join(f"{n} {k}" for k, n in sorted(by.items())) or "no tasks", ""]
        for t in sorted(tasks, key=lambda t: t.id):
            extra = f", {t.failures} failed attempt(s)" if t.failures else ""
            who = f" ({t.assignee})" if t.assignee else ""
            lines.append(f"- **#{t.id} {t.title}** [{t.status}]{who}{extra}")
            if t.result:
                lines.append("  " + t.result.strip().replace("\n", "\n  ")[:600])
        return "\n".join(lines)

    def render(self) -> str:
        tasks = self.list()
        return "\n".join(t.line() for t in tasks) or "(board is empty)"

    # -- internals ------------------------------------------------------

    def _row(self, id: int) -> sqlite3.Row | None:
        with self._lock:
            return self._db.execute("SELECT * FROM tasks WHERE id=?", (id,)).fetchone()

    def _set(self, id: int, **cols: Any) -> None:
        cols["updated"] = time.time()
        sets = ", ".join(f"{k}=?" for k in cols)
        self._db.execute(f"UPDATE tasks SET {sets} WHERE id=?", (*cols.values(), id))

    # -- tools ----------------------------------------------------------

    def tools(self, agent: str, *, can_add: bool = True, check: Any = None, cwd: Any = None) -> list[Tool]:
        """Board tools acting as *agent*.  Give each agent its own call, so claims carry its name.

        With *check*, ``board_complete`` runs it (in *cwd*) and refuses to finish the task until it passes."""

        def board_list(status: str = "") -> str:
            """Show the task board, best tasks first. Optionally filter by status: todo, claimed, done or blocked."""
            if status and status not in STATUSES:
                raise ValueError(f"status must be one of {', '.join(STATUSES)}")
            tasks = self.list(status or None)
            return "\n".join(t.line() for t in tasks) or "no tasks"

        def board_get(id: int) -> str:
            """Show one task in full: description, status, owner and result."""
            t = self.get(id)
            return json.dumps({k: v for k, v in asdict(t).items() if k not in ("lease_until", "created", "updated")}, indent=1)

        def board_claim(id: int = 0) -> str:
            """Claim a task so no one else works on it. With no id you get the highest-priority task that is ready. Returns the task, or says nothing is available."""
            t = self.claim(agent, id or None)
            if t is None:
                return "no task available to claim"
            return f"Claimed #{t.id}: {t.title}\n{t.description}".strip()

        def board_complete(id: int, result: str) -> str:
            """Mark your claimed task done and say what you did (files changed, branch, PR link)."""
            return f"Completed {self.complete(agent, id, result, check=check, cwd=cwd).line()}"

        def board_release(id: int, note: str = "") -> str:
            """Give a claimed task back to the board, with a note for whoever takes it next."""
            return f"Released {self.release(agent, id, note).line()}"

        def board_block(id: int, reason: str) -> str:
            """Mark your claimed task blocked and say why (missing info, failing dependency)."""
            return f"Blocked {self.block(agent, id, reason).line()}"

        def board_heartbeat(id: int) -> str:
            """Renew your claim on a long task so it is not handed to someone else."""
            return f"Renewed {self.heartbeat(agent, id).line()}"

        def board_add(title: str, description: str = "", priority: int = 0, depends_on: list[int] | None = None, check: str = "") -> str:
            """Add a task to the board. depends_on lists task ids that must be done first. Higher priority is picked first. check is a command that must pass for the task to count as done (like 'pytest tests/test_x.py -q')."""
            return f"Added {self.add(title, description, priority=priority, depends_on=depends_on or [], check=check).line()}"

        fns: list[Any] = [board_list, board_get, board_claim, board_complete, board_release, board_block, board_heartbeat]
        if can_add:
            fns.append(board_add)
        return [Tool(f, name=f.__name__) for f in fns]


def _task(r: sqlite3.Row) -> BoardTask:
    d = dict(r)
    d["depends_on"] = tuple(json.loads(d["depends_on"]))
    d["check"] = d.pop("check_cmd")
    return BoardTask(**d)


def _claimable(row: sqlite3.Row, done: set[int], now: float) -> bool:
    if row["status"] == "todo":
        pass
    elif row["status"] == "claimed" and row["lease_until"] < now:
        pass  # lease expired: take over
    else:
        return False
    return all(d in done for d in json.loads(row["depends_on"]))


def _why(row: sqlite3.Row, done: set[int], now: float) -> str:
    if row["status"] == "claimed" and row["lease_until"] >= now:
        return f"claimed by {row['assignee']}"
    if row["status"] in ("done", "blocked"):
        return row["status"]
    missing = [d for d in json.loads(row["depends_on"]) if d not in done]
    return f"waiting on #{', #'.join(map(str, missing))}" if missing else row["status"]
