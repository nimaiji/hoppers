"""Run commands and Python code. Opt-in: nothing here exists until you ask for it."""

from __future__ import annotations

import asyncio
import os
import shlex
import signal
import sys
import tempfile
from pathlib import Path
from typing import Mapping, Sequence

from hoppers.toolchain._common import Sandbox, truncate
from hoppers.tools import Tool


class ShellTools:
    """``run_command`` and ``run_python``, run inside a working directory.

    This is guard rails, not a security boundary.  The child runs as you,
    in the root, with a timeout, an output cap and a trimmed environment,
    but it can still touch anything your user can.  For untrusted code run
    the whole process in a container.

    Parameters
    ----------
    root:
        Working directory for every child.
    allow_execution:
        Must be ``True``.  The explicit opt-in keeps a stray import from
        handing a model a shell.
    allowed_commands:
        If given, ``run_command`` runs the command directly (no shell, so no
        pipes or ``&&``) and only for programs on this list.  If ``None``
        the command goes to ``/bin/sh``.
    timeout:
        Seconds before the child's whole process group is killed.
    max_output:
        Characters of combined output returned.
    env:
        Extra environment variables for the child.
    """

    def __init__(
        self,
        root: str | Path = ".",
        *,
        allow_execution: bool = False,
        allowed_commands: Sequence[str] | None = None,
        timeout: float = 30.0,
        max_output: int = 20_000,
        env: Mapping[str, str] | None = None,
    ) -> None:
        if not allow_execution:
            raise PermissionError(
                "command execution is off by default; pass allow_execution=True to enable it"
            )
        self.box = Sandbox(root)
        self.allowed_commands = list(allowed_commands) if allowed_commands is not None else None
        self.timeout = timeout
        self.max_output = max_output
        self._env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "HOME": str(self.box.root),
            "LANG": os.environ.get("LANG", "C.UTF-8"),
            "PYTHONIOENCODING": "utf-8",
            **(env or {}),
        }

    async def _exec(self, proc_factory, timeout: float | None) -> str:
        limit = min(timeout, self.timeout) if timeout else self.timeout
        proc = await proc_factory()
        try:
            out, _ = await asyncio.wait_for(proc.communicate(), limit)
            timed_out = False
        except asyncio.TimeoutError:
            timed_out = True
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            out, _ = await proc.communicate()
        text = truncate(out.decode("utf-8", errors="replace"), self.max_output)
        if timed_out:
            return f"{text}\n[killed: timed out after {limit:g}s]".strip()
        return f"{text}\n[exit code {proc.returncode}]".strip()

    async def run_command(self, command: str, timeout: float | None = None) -> str:
        """Run a command in the working directory. Returns combined stdout and stderr, then the exit code."""
        kw = dict(
            cwd=self.box.root,
            env=self._env,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            start_new_session=True,
        )
        if self.allowed_commands is None:
            return await self._exec(lambda: asyncio.create_subprocess_shell(command, **kw), timeout)
        argv = shlex.split(command)
        if not argv:
            raise ValueError("empty command")
        if argv[0] not in self.allowed_commands:
            raise PermissionError(
                f"{argv[0]!r} is not allowed. Allowed: {', '.join(self.allowed_commands)}"
            )
        return await self._exec(lambda: asyncio.create_subprocess_exec(*argv, **kw), timeout)

    async def run_python(self, code: str, timeout: float | None = None) -> str:
        """Run Python code in a fresh interpreter in the working directory. Print what you want back."""
        fd, name = tempfile.mkstemp(suffix=".py", prefix="hop-run-")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(code)
        try:
            return await self._exec(
                lambda: asyncio.create_subprocess_exec(
                    sys.executable,
                    "-I",
                    name,
                    cwd=self.box.root,
                    env=self._env,
                    stdin=asyncio.subprocess.DEVNULL,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.STDOUT,
                    start_new_session=True,
                ),
                timeout,
            )
        finally:
            os.unlink(name)

    def tools(self) -> list[Tool]:
        return [Tool(self.run_command, name="run_command"), Tool(self.run_python, name="run_python")]
