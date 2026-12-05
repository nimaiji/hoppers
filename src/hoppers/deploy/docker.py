"""Single-host Docker deployment."""

from __future__ import annotations

import json
from dataclasses import dataclass

from hoppers.deploy._base import Command, Target


def dockerfile(t: Target) -> str:
    extras = "serve"
    return f"""\
FROM python:{t.python}-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /srv
COPY . /srv
RUN pip install "hoppers[{extras}]" \\
 && if [ -f requirements.txt ]; then pip install -r requirements.txt; fi
RUN useradd --create-home hoppers
USER hoppers
EXPOSE {t.port}
HEALTHCHECK --interval=15s --timeout=3s CMD python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:{t.port}/healthz')"
CMD {json.dumps(t._server_cmd())}
"""


def dockerignore() -> str:
    return ".git\n.venv\n__pycache__\n*.pyc\n.env\ndeploy\n"


@dataclass
class Docker(Target):
    """Build the image and run one container with ``docker run``."""

    def files(self) -> dict[str, str]:
        return {"Dockerfile": dockerfile(self), ".dockerignore": dockerignore()}

    def deploy_commands(self) -> list[Command]:
        ctx = str(self.context)
        run = ["docker", "run", "-d", "--name", self.name, "--restart", "unless-stopped",
               "-p", f"{self.port}:{self.port}", "--cpus", self.cpu, "--memory", _docker_mem(self.memory)]
        for k, v in self.env.items():
            run += ["-e", f"{k}={v}"]
        for s in self.secrets:
            run += ["-e", s]  # value is passed through from the caller's environment
        run.append(self.image)
        return [
            Command(("docker", "build", "-f", f"{self.out_path}/Dockerfile", "-t", self.image, ctx)),
            Command(("docker", "rm", "-f", self.name)),
            Command(tuple(run)),
        ]

    def status_commands(self) -> list[Command]:
        return [Command(("docker", "ps", "--filter", f"name=^{self.name}$"))]

    def destroy_commands(self) -> list[Command]:
        return [Command(("docker", "rm", "-f", self.name))]


def _docker_mem(mem: str) -> str:
    """Kubernetes-style sizes (Gi, Mi) to Docker's (g, m)."""
    return mem.replace("Gi", "g").replace("Mi", "m")
