"""CodeKit: the coding tools wired together, plus a ready-made prompt."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, Sequence

from hoppers.code.board import TaskBoard
from hoppers.code.git import GitTools
from hoppers.code.github import GitHubTools
from hoppers.code.loopguard import guard_loops
from hoppers.code.plan import PlanTools, TodoList
from hoppers.code.sandbox import DockerTools
from hoppers.code.workspace import CodeTools
from hoppers.toolchain.shell import ShellTools
from hoppers.tools import Tool

CODING_PROMPT = """\
You are a careful software engineer working in the project at the current root.

How you work:
- Look before you change. Use grep, glob and outline to find the code, then read_file the parts you will touch. Do not guess file contents or APIs.
- {plan_rule}
- Keep a todo list for the task. Mark one item doing at a time and done only after you checked it.
- Make small, exact edits with edit_file or multi_edit. Match the style of the surrounding code. Do not rewrite files you only need to patch, and do not touch unrelated code.
- After changes, run the project's tests or checks if you can, and read git_diff to review your own work before you say you are done.
- If a tool refuses something (protected file, plan not approved, command not allowed), do not look for a way around it. Say what you need.
{board_rule}
When you finish, say what you changed, how you checked it, and anything left undone.\
"""

_BOARD_RULE = """\
- Work comes from the shared task board. board_claim a task, do it, then board_complete it with a short result. If you cannot finish, board_release or board_block it with a reason so someone else can act. Never work on a task you did not claim.
"""


class CodeKit:
    """All the coding tools for one agent, configured in one place.

    Parameters
    ----------
    root:
        Project root; everything is confined to it.
    read_only:
        Reading, searching, diffing and GitHub reads only.
    plan:
        ``False``: no planning tools.  ``"auto"``: the agent must record a
        plan first, which is approved at once.  ``"review"``: the plan must
        be approved by you (``kit.plan.approve()``) or a reviewer agent
        before any file changes.
    git:
        Add the git tools.  ``allow_commit`` also adds branch and commit.
    github:
        ``True`` to use the ``origin`` remote, or an ``"owner/name"`` string.
        ``github_write`` adds pull request, issue and comment tools.
    board:
        A shared :class:`TaskBoard`.  The agent's tools are bound to *agent*.
    shell:
        ``False``: no shell.  ``True``: ``run_command`` limited to a list of test and build
        programs.  A list: your own allowed programs.  A ``DockerTools``: commands run in a
        throwaway container instead of on your machine.
    loop_guard:
        Refuse the same tool call (same arguments) made this many times in a row; ``None`` to turn off.
    todo:
        Add the todo list.
    check:
        A ``CommandCheck`` (or any ``(task, cwd) -> CheckResult``): ``board_complete`` then
        refuses to finish a task until the check passes in the project root.
    """

    def __init__(
        self,
        root: str | Path = ".",
        *,
        agent: str = "agent",
        read_only: bool = False,
        plan: Literal[False, "auto", "review"] = "auto",
        git: bool = True,
        allow_commit: bool = False,
        github: bool | str = False,
        github_write: bool = False,
        github_token: str | None = None,
        board: TaskBoard | None = None,
        shell: bool | Sequence[str] | DockerTools = False,
        todo: bool = True,
        require_read: bool = True,
        check: Any = None,
        loop_guard: int | None = 3,
    ) -> None:
        self.agent = agent
        self.board = board
        self.check = check
        self.loop_guard = loop_guard
        self.plan: PlanTools | None = PlanTools(auto_approve=(plan == "auto")) if plan and not read_only else None
        self.todo: TodoList | None = TodoList() if todo else None
        gate = self.plan.gate if self.plan else None
        self.files = CodeTools(root, read_only=read_only, gate=gate, require_read=require_read)
        self.git = GitTools(root, read_only=read_only, gate=gate, allow_commit=allow_commit) if git else None
        self.github = (
            GitHubTools(github if isinstance(github, str) else None, root=root, token=github_token, allow_write=github_write and not read_only)
            if github
            else None
        )
        self.shell: ShellTools | DockerTools | None = None
        if isinstance(shell, DockerTools):
            self.shell = None if read_only else shell
        elif shell and not read_only:
            allowed = None if shell is True else list(shell)
            self.shell = ShellTools(
                root,
                allow_execution=True,
                allowed_commands=allowed or list(DEFAULT_TEST_COMMANDS),
                timeout=300.0,
            )

    @property
    def root(self) -> Path:
        return self.files.root

    def tools(self) -> list[Tool]:
        out = self.files.tools()
        if self.git:
            out += self.git.tools()
        if self.github:
            out += self.github.tools()
        if self.plan:
            out += self.plan.tools()
        if self.todo:
            out += self.todo.tools()
        if self.board:
            out += self.board.tools(self.agent, check=self.check, cwd=self.root)
        if self.shell:
            out += [t for t in self.shell.tools() if t.name == "run_command"]
        return guard_loops(out, max_repeats=self.loop_guard) if self.loop_guard else out

    def instructions(self, extra: str = "") -> str:
        """A system prompt for a coding agent that matches the tools in this kit."""
        if self.plan is None:
            rule = "Think through the change before you start editing."
        elif self.plan.auto_approve:
            rule = "Before you edit anything, call submit_plan with your goal and ordered steps."
        else:
            rule = "Before you edit anything, call submit_plan and wait for approval. You may keep reading while you wait."
        text = CODING_PROMPT.format(plan_rule=rule, board_rule=_BOARD_RULE if self.board else "")
        return f"{text}\n\n{extra}" if extra else text

    def context(self) -> str:
        """Current plan, todos and board as text, for adding to the agent's context each turn."""
        parts = []
        if self.plan:
            parts.append(self.plan.render())
        if self.todo:
            parts.append("Todos:\n" + self.todo.render())
        if self.board:
            parts.append("Board:\n" + self.board.render())
        return "\n\n".join(parts)


#: Programs ``shell=True`` allows: test runners, linters and build tools.
DEFAULT_TEST_COMMANDS = (
    "pytest", "python", "python3", "uv", "ruff", "mypy", "pyright",
    "npm", "npx", "pnpm", "yarn", "node", "tsc", "jest", "vitest",
    "cargo", "go", "make", "mvn", "gradle", "dotnet", "ls", "cat", "wc",
)
