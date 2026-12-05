"""Verification checks: a task counts as done only when a command passes."""

from __future__ import annotations

import os
import shlex
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence



@dataclass
class CheckResult:
    ok: bool
    output: str = ""


class CommandCheck:
    """Run a command (no shell) and pass when it exits with 0.

    Use it as ``TaskBoard.complete(..., check=CommandCheck("pytest -q"))`` or
    ``board.tools(agent, check=CommandCheck(...), cwd=folder)``.  A task's own
    ``check`` command (set when it was added) wins over the default.

    Parameters
    ----------
    command:
        Default command, such as ``"pytest -q"`` or ``["ruff", "check", "."]``.
        With ``None``, tasks without their own check always pass unless
        ``required`` is set.
    allowed:
        If given, only these programs may run, whether the default or a
        task's own check (which a model may have written).  A guard rail,
        like the shell tool's allowlist.
    required:
        A task with no check at all fails instead of passing.
    """

    def __init__(
        self,
        command: str | Sequence[str] | None = None,
        *,
        allowed: Sequence[str] | None = ("pytest", "python", "python3", "uv", "ruff", "mypy", "pyright", "npm", "npx", "pnpm", "yarn", "node", "tsc", "cargo", "go", "make"),
        timeout: float = 300.0,
        max_output: int = 4000,
        required: bool = False,
        env: dict[str, str] | None = None,
    ) -> None:
        self.command = command
        self.allowed = list(allowed) if allowed is not None else None
        self.timeout = timeout
        self.max_output = max_output
        self.required = required
        self.env = env

    def __call__(self, task: Any, cwd: str | Path | None) -> CheckResult:
        cmd = (getattr(task, "check", "") or None) or self.command
        if cmd is None:
            return CheckResult(not self.required, "no check is defined for this task" if self.required else "")
        argv = shlex.split(cmd) if isinstance(cmd, str) else list(cmd)
        if not argv:
            return CheckResult(not self.required, "")
        if self.allowed is not None and argv[0] not in self.allowed:
            return CheckResult(False, f"check program {argv[0]!r} is not allowed")
        env = {**os.environ, **(self.env or {}), "PYTHONDONTWRITEBYTECODE": "1"}
        try:
            p = subprocess.run(argv, cwd=cwd, capture_output=True, text=True, timeout=self.timeout, stdin=subprocess.DEVNULL, env=env)
        except subprocess.TimeoutExpired:
            return CheckResult(False, f"`{shlex.join(argv)}` timed out after {self.timeout:g}s")
        except OSError as exc:
            return CheckResult(False, f"could not run `{shlex.join(argv)}`: {exc}")
        out = (p.stdout + p.stderr).strip()
        # Failures are what the agent needs: keep the end, where pytest puts its summary.
        if len(out) > self.max_output:
            out = "[... earlier output cut]\n" + out[-self.max_output:]
        header = f"`{shlex.join(argv)}` exited with {p.returncode}"
        return CheckResult(p.returncode == 0, f"{header}\n{out}".strip())
