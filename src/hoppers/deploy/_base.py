"""Shared pieces for deployment targets.

A target renders plain files (Dockerfile, compose file, manifests) and runs
the user's own CLI (``docker``, ``kubectl``) to deploy them. Nothing here
talks to a cloud API, and secret values are never written to the rendered
files: they are read from the environment at deploy time.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Mapping

_NAME_RE = re.compile(r"^[a-z0-9]([-a-z0-9]*[a-z0-9])?$")
_APP_RE = re.compile(r"^[A-Za-z_][\w.]*:[A-Za-z_]\w*$")


class DeployError(RuntimeError):
    """A deployment step failed or the settings are invalid."""


@dataclass(frozen=True)
class Command:
    """One shell command a target will run. ``input`` is sent on stdin."""

    argv: tuple[str, ...]
    input: str | None = None
    # Shown instead of ``input`` when the plan is printed (it may hold secrets).
    input_label: str = ""

    def __str__(self) -> str:
        text = " ".join(self.argv)
        return f"{text} <<< {self.input_label or '(stdin)'}" if self.input is not None else text


Runner = Callable[[Command], str]


def subprocess_runner(cmd: Command) -> str:
    """Run ``cmd`` with the user's own CLI and return its stdout."""
    if shutil.which(cmd.argv[0]) is None:
        raise DeployError(f"`{cmd.argv[0]}` was not found on PATH")
    done = subprocess.run(
        cmd.argv, input=cmd.input, text=True, capture_output=True, check=False
    )
    if done.returncode != 0:
        raise DeployError(f"`{cmd}` failed:\n{done.stderr.strip() or done.stdout.strip()}")
    return done.stdout


@dataclass
class Plan:
    """What a target would do: files it writes and commands it runs."""

    files: dict[str, str]
    commands: list[Command]

    def __str__(self) -> str:
        lines = ["Files:", *(f"  {p}" for p in self.files), "Commands:"]
        lines += [f"  $ {c}" for c in self.commands]
        return "\n".join(lines)


@dataclass
class Target:
    """Settings every target shares.

    Parameters
    ----------
    app:
        ``"module:attr"`` of the object that holds your Hoppers ``App``.
    name:
        Service name (lowercase letters, digits and dashes).
    port, replicas:
        HTTP port and service replicas. Sessions live in the memory of the
        replica that created them, so put a session-sticky router in front
        when replicas > 1.
    env:
        Plain environment variables. They are written to the rendered files.
    secrets:
        Names of variables read from your environment at deploy time. Their
        values never appear in rendered files or printed plans.
    cpu, memory:
        Per-container limits, e.g. ``"1"`` and ``"1Gi"``.
    context:
        Project directory used as the build context. It may hold a
        ``requirements.txt`` that is installed into the image.
    out_dir:
        Where ``render`` writes files, relative to ``context``.
    python:
        Python version of the image.
    """

    app: str
    name: str = "hoppers"
    port: int = 8000
    replicas: int = 1
    env: Mapping[str, str] = field(default_factory=dict)
    secrets: tuple[str, ...] = ()
    cpu: str = "1"
    memory: str = "1Gi"
    context: str | Path = "."
    out_dir: str | Path = "deploy"
    python: str = "3.12"
    runner: Runner = field(default=subprocess_runner, repr=False)

    def __post_init__(self) -> None:
        if not _APP_RE.match(self.app):
            raise DeployError(f"app must look like 'module:attr', got {self.app!r}")
        if not _NAME_RE.match(self.name):
            raise DeployError(f"name {self.name!r} must be lowercase letters, digits and dashes")
        if not 0 < self.port < 65536:
            raise DeployError(f"port {self.port} is out of range")
        if self.replicas < 1:
            raise DeployError("replicas must be >= 1")
        self.secrets = tuple(self.secrets)

    # -- to be provided by each target ------------------------------------

    def files(self) -> dict[str, str]:
        raise NotImplementedError

    def deploy_commands(self) -> list[Command]:
        raise NotImplementedError

    def status_commands(self) -> list[Command]:
        raise NotImplementedError

    def destroy_commands(self) -> list[Command]:
        raise NotImplementedError

    # -- public API -------------------------------------------------------

    def plan(self) -> Plan:
        """Describe the files and commands. Changes nothing."""
        return Plan(self.files(), self.deploy_commands())

    def render(self) -> list[Path]:
        """Write the files under ``context/out_dir`` and return their paths."""
        base = Path(self.out_path)
        written = []
        for rel, text in self.files().items():
            path = base / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
            written.append(path)
        return written

    def deploy(self, *, yes: bool = False, confirm: Callable[[str], bool] | None = None) -> list[str]:
        """Render the files and run the deploy commands.

        Without ``yes=True`` the plan is shown and the user must confirm.
        """
        self._check_secrets()
        plan = self.plan()
        if not yes:
            ask = confirm or (lambda text: input(f"{text}\nProceed? [y/N] ").lower() == "y")
            if not ask(str(plan)):
                raise DeployError("cancelled")
        self.render()
        return [self.runner(c) for c in plan.commands]

    def status(self) -> list[str]:
        return [self.runner(c) for c in self.status_commands()]

    def destroy(self) -> list[str]:
        return [self.runner(c) for c in self.destroy_commands()]

    # -- helpers ----------------------------------------------------------

    def _check_secrets(self) -> None:
        missing = [s for s in self.secrets if s not in os.environ]
        if missing:
            raise DeployError(f"secrets not set in the environment: {', '.join(missing)}")

    def _server_cmd(self) -> list[str]:
        return ["hoppers", "serve", self.app, "--host", "0.0.0.0", "--port", str(self.port)]

    @property
    def image(self) -> str:
        return f"{self.name}:latest"

    @property
    def out_path(self) -> str:
        """Directory the rendered files are written to."""
        return str(Path(self.context) / self.out_dir)
