"""Plan before implementing, and a per-task todo list."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any

from hoppers.tools import Tool


class PlanTools:
    """A plan-first gate.

    The agent calls ``submit_plan``.  Until the plan is approved, any tool
    wired to :meth:`gate` (``CodeTools(gate=plan.gate)``) refuses to change
    files.  Approval is yours, from Python: ``plan.approve()``.  Options:

    * ``auto_approve=True``: the plan is recorded and approved at once.  The
      agent still has to state its plan first, but nobody blocks it.
    * ``reviewer_tools=True``: ``tools(reviewer=True)`` adds ``approve_plan`` /
      ``reject_plan`` for a *second* agent that reviews the first one's work.

    One ``PlanTools`` is one plan; make one per task or per agent.
    """

    def __init__(self, *, auto_approve: bool = False) -> None:
        self.auto_approve = auto_approve
        self.goal = ""
        self.steps: list[str] = []
        self.status = "none"  # none | proposed | approved | rejected
        self.feedback = ""
        self._lock = threading.Lock()

    # -- python side ----------------------------------------------------

    def approve(self) -> None:
        with self._lock:
            if self.status in ("none",):
                raise ValueError("no plan has been submitted")
            self.status, self.feedback = "approved", ""

    def reject(self, feedback: str = "") -> None:
        with self._lock:
            self.status, self.feedback = "rejected", feedback

    def gate(self) -> str | None:
        """For ``CodeTools(gate=...)``: ``None`` once approved, else the reason."""
        if self.status == "approved":
            return None
        if self.status == "proposed":
            return "your plan is waiting for approval; do not change files yet"
        if self.status == "rejected":
            return f"your plan was rejected: {self.feedback or 'no reason given'}. Call submit_plan with a revised plan"
        return "no plan yet: call submit_plan with your goal and steps before changing files"

    def render(self) -> str:
        if self.status == "none":
            return "(no plan yet)"
        lines = [f"Plan [{self.status}]: {self.goal}"] + [f"{i}. {s}" for i, s in enumerate(self.steps, 1)]
        if self.feedback:
            lines.append(f"Feedback: {self.feedback}")
        return "\n".join(lines)

    # -- tools ----------------------------------------------------------

    def submit_plan(self, goal: str, steps: list[str]) -> str:
        """Record your plan before you start editing: the goal in one sentence and the ordered steps. Resubmit to revise it."""
        steps = [s.strip() for s in steps if s.strip()]
        if not goal.strip() or not steps:
            raise ValueError("a plan needs a goal and at least one step")
        with self._lock:
            self.goal, self.steps, self.feedback = goal.strip(), steps, ""
            self.status = "approved" if self.auto_approve else "proposed"
        if self.auto_approve:
            return "Plan recorded and approved. You can start making changes."
        return "Plan submitted. Wait for approval; you can keep reading and searching meanwhile."

    def show_plan(self) -> str:
        """Show the current plan and whether it is approved."""
        return self.render()

    def approve_plan(self) -> str:
        """(Reviewer) Approve the submitted plan."""
        self.approve()
        return "Plan approved."

    def reject_plan(self, feedback: str) -> str:
        """(Reviewer) Send the plan back with what to change."""
        self.reject(feedback)
        return "Plan rejected."

    def tools(self, *, reviewer: bool = False) -> list[Tool]:
        fns: list[Any] = [self.submit_plan, self.show_plan]
        if reviewer:
            fns = [self.show_plan, self.approve_plan, self.reject_plan]
        return [Tool(f, name=f.__name__) for f in fns]


@dataclass
class TodoItem:
    id: int
    text: str
    status: str = "pending"  # pending | doing | done


@dataclass
class TodoList:
    """A short checklist the agent keeps for its current task.

    ``render()`` gives text you can put in the agent's context each turn, so
    the list survives long sessions.
    """

    items: list[TodoItem] = field(default_factory=list)
    _next: int = 1

    def add(self, texts: list[str]) -> list[TodoItem]:
        out = []
        for t in texts:
            if t.strip():
                item = TodoItem(self._next, t.strip())
                self._next += 1
                self.items.append(item)
                out.append(item)
        return out

    def set(self, id: int, status: str) -> TodoItem:
        if status not in ("pending", "doing", "done"):
            raise ValueError("status must be pending, doing or done")
        for it in self.items:
            if it.id == id:
                it.status = status
                return it
        raise KeyError(f"no todo with id {id}")

    def render(self) -> str:
        if not self.items:
            return "(no todos)"
        mark = {"pending": "[ ]", "doing": "[~]", "done": "[x]"}
        return "\n".join(f"{mark[i.status]} {i.id}. {i.text}" for i in self.items)

    # -- tools ----------------------------------------------------------

    def todo_add(self, items: list[str]) -> str:
        """Add steps to your todo list. Keep each one small and checkable."""
        self.add(items)
        return self.render()

    def todo_update(self, id: int, status: str) -> str:
        """Mark a todo pending, doing or done. Keep at most one doing at a time, and mark done only after checking."""
        self.set(id, status)
        return self.render()

    def todo_list(self) -> str:
        """Show your todo list."""
        return self.render()

    def todo_clear_done(self) -> str:
        """Remove finished todos from the list."""
        self.items = [i for i in self.items if i.status != "done"]
        return self.render()

    def tools(self) -> list[Tool]:
        return [Tool(f, name=f.__name__) for f in (self.todo_add, self.todo_update, self.todo_list, self.todo_clear_done)]
