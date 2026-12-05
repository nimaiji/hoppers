"""docker compose deployment: the service."""

from __future__ import annotations

import os
from dataclasses import dataclass

import yaml

from hoppers.deploy._base import Command, Target
from hoppers.deploy.docker import dockerfile, dockerignore


@dataclass
class Compose(Target):
    """Render ``compose.yml`` and run ``docker compose up``."""

    def _compose(self) -> dict:
        environment = [f"{k}={v}" for k, v in self.env.items()] + list(self.secrets)
        common = {
            "build": {"context": os.path.relpath(self.context, self.out_path), "dockerfile": f"{os.path.relpath(self.out_path, self.context)}/Dockerfile"},
            "image": self.image,
            "restart": "unless-stopped",
            "environment": environment,
            "mem_limit": self.memory.replace("Gi", "g").replace("Mi", "m"),
            "cpus": float(self.cpu),
        }
        services = {
            self.name: {
                **common,
                "command": self._server_cmd(),
                "ports": [f"{self.port}:{self.port}"],
                "deploy": {"replicas": self.replicas},
            }
        }
        return {"name": self.name, "services": services}

    def files(self) -> dict[str, str]:
        return {
            "Dockerfile": dockerfile(self),
            ".dockerignore": dockerignore(),
            "compose.yml": yaml.safe_dump(self._compose(), sort_keys=False),
        }

    def _base(self) -> tuple[str, ...]:
        return ("docker", "compose", "-f", f"{self.out_path}/compose.yml")

    def deploy_commands(self) -> list[Command]:
        return [Command((*self._base(), "up", "-d", "--build"))]

    def status_commands(self) -> list[Command]:
        return [Command((*self._base(), "ps"))]

    def destroy_commands(self) -> list[Command]:
        return [Command((*self._base(), "down"))]
