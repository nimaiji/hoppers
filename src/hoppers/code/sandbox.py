"""Run commands in a Docker container instead of on the host."""

from __future__ import annotations

import asyncio
import shutil
from pathlib import Path
from typing import Sequence

from hoppers.toolchain._common import Sandbox, truncate
from hoppers.tools import Tool


class DockerTools:
    """``run_command`` that executes inside a throwaway container.

    The project folder is mounted at ``/work``; nothing else of the host is visible.
    By default the container has no network, a memory and CPU cap, a read-only root
    filesystem apart from ``/work`` and ``/tmp``, no extra Linux capabilities, and runs as
    your user so files it writes stay yours.  The container is removed afterwards.

    This is much stronger than the allowlisted shell, but it is still only as safe as your
    Docker setup.  It has not been run against a real Docker daemon by the library's tests,
    which check the exact ``docker run`` command line.

    Parameters
    ----------
    root:
        Project folder, mounted read-write at ``/work``.
    image:
        Image to run.  It must contain what your commands need (``python:3.12-slim`` has Python
        but not pytest; build or pick an image that has your test tools, or set ``network=True``
        and install first).
    network:
        Allow network access (needed to install packages).
    allowed_commands:
        If given, only these programs may be started (the command is split like a shell
        line but run without a shell, so no pipes or ``&&``).  Without it the command runs
        through ``sh -c`` inside the container.
    """

    def __init__(
        self,
        root: str | Path = ".",
        *,
        image: str = "python:3.12-slim",
        network: bool = False,
        memory: str = "1g",
        cpus: str = "1",
        timeout: float = 300.0,
        max_output: int = 20_000,
        allowed_commands: Sequence[str] | None = None,
        user: str | None = None,
    ) -> None:
        self.box = Sandbox(root)
        self.image, self.network, self.memory, self.cpus = image, network, memory, cpus
        self.timeout, self.max_output = timeout, max_output
        self.allowed_commands = list(allowed_commands) if allowed_commands is not None else None
        self.user = user

    def docker_argv(self, command: str) -> list[str]:
        """The exact ``docker run`` command line for *command* (for tests and for you to read)."""
        import os
        import shlex

        user = self.user if self.user is not None else (f"{os.getuid()}:{os.getgid()}" if hasattr(os, "getuid") else "")
        argv = [
            "docker", "run", "--rm", "-i", "--init",
            "--network", "bridge" if self.network else "none",
            "--memory", self.memory, "--cpus", self.cpus, "--pids-limit", "256",
            "--read-only", "--tmpfs", "/tmp", "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
            "-v", f"{self.box.root}:/work", "-w", "/work", "-e", "HOME=/tmp",
        ]
        if user:
            argv += ["--user", user]
        argv.append(self.image)
        if self.allowed_commands is None:
            return argv + ["sh", "-c", command]
        parts = shlex.split(command)
        if not parts:
            raise ValueError("empty command")
        if parts[0] not in self.allowed_commands:
            raise PermissionError(f"{parts[0]!r} is not allowed. Allowed: {', '.join(self.allowed_commands)}")
        return argv + parts

    async def run_command(self, command: str, timeout: float | None = None) -> str:
        """Run a command inside a throwaway container with the project mounted at /work. Returns combined output and the exit code."""
        argv = self.docker_argv(command)
        if not shutil.which("docker"):
            raise RuntimeError("docker is not installed or not on PATH")
        limit = min(timeout, self.timeout) if timeout else self.timeout
        proc = await asyncio.create_subprocess_exec(
            *argv, stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT
        )
        try:
            out, _ = await asyncio.wait_for(proc.communicate(), limit)
            note = ""
        except asyncio.TimeoutError:
            proc.kill()
            out, _ = await proc.communicate()
            note = f"\n[killed: timed out after {limit:g}s]"
        text = truncate(out.decode("utf-8", errors="replace"), self.max_output)
        return f"{text}{note}\n[exit code {proc.returncode}]".strip()

    def tools(self) -> list[Tool]:
        return [Tool(self.run_command, name="run_command")]
