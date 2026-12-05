"""Kubernetes deployment: Deployment and Service."""

from __future__ import annotations

import os
from dataclasses import dataclass

import yaml

from hoppers.deploy._base import Command, Target
from hoppers.deploy.docker import dockerfile, dockerignore


@dataclass
class Kubernetes(Target):
    """Render manifests and apply them with ``kubectl``.

    ``namespace`` is created if needed. ``image`` pushes are not done for
    you: set ``registry`` (e.g. ``"ghcr.io/me"``) to tag and push the image
    so the cluster can pull it, or leave it empty for local clusters such as
    kind or minikube where you load the image yourself.
    """

    namespace: str = "default"
    registry: str = ""

    @property
    def image(self) -> str:  # type: ignore[override]
        return f"{self.registry.rstrip('/')}/{self.name}:latest" if self.registry else f"{self.name}:latest"

    @property
    def _secret_name(self) -> str:
        return f"{self.name}-secrets"

    def _container(self, command: list[str], with_port: bool) -> dict:
        c: dict = {
            "name": self.name,
            "image": self.image,
            "command": command[:1],
            "args": command[1:],
            "env": [{"name": k, "value": str(v)} for k, v in self.env.items()],
            "envFrom": [{"secretRef": {"name": self._secret_name}}] if self.secrets else [],
            "resources": {
                "requests": {"cpu": self.cpu, "memory": self.memory},
                "limits": {"cpu": self.cpu, "memory": self.memory},
            },
        }
        if with_port:
            c["ports"] = [{"containerPort": self.port}]
            c["readinessProbe"] = {"httpGet": {"path": "/readyz", "port": self.port}, "periodSeconds": 5}
            c["livenessProbe"] = {"httpGet": {"path": "/healthz", "port": self.port}, "periodSeconds": 15}
        return {k: v for k, v in c.items() if v != []}

    def _deployment(self, name: str, replicas: int, command: list[str], with_port: bool) -> dict:
        labels = {"app": name}
        return {
            "apiVersion": "apps/v1",
            "kind": "Deployment",
            "metadata": {"name": name, "namespace": self.namespace, "labels": labels},
            "spec": {
                "replicas": replicas,
                "selector": {"matchLabels": labels},
                "template": {
                    "metadata": {"labels": labels},
                    "spec": {
                        "terminationGracePeriodSeconds": 60,
                        "containers": [self._container(command, with_port)],
                    },
                },
            },
        }

    def manifests(self) -> list[dict]:
        docs = [
            self._deployment(self.name, self.replicas, self._server_cmd(), True),
            {
                "apiVersion": "v1",
                "kind": "Service",
                "metadata": {"name": self.name, "namespace": self.namespace},
                "spec": {
                    "selector": {"app": self.name},
                    "ports": [{"port": 80, "targetPort": self.port}],
                },
            },
        ]
        return docs

    def files(self) -> dict[str, str]:
        return {
            "Dockerfile": dockerfile(self),
            ".dockerignore": dockerignore(),
            "k8s.yaml": yaml.safe_dump_all(self.manifests(), sort_keys=False),
        }

    def _kubectl(self, *args: str) -> tuple[str, ...]:
        return ("kubectl", "-n", self.namespace, *args)

    def deploy_commands(self) -> list[Command]:
        cmds = [Command(("docker", "build", "-f", f"{self.out_path}/Dockerfile", "-t", self.image, str(self.context)))]
        if self.registry:
            cmds.append(Command(("docker", "push", self.image)))
        if self.namespace != "default":
            ns = yaml.safe_dump({"apiVersion": "v1", "kind": "Namespace", "metadata": {"name": self.namespace}})
            cmds.append(Command(("kubectl", "apply", "-f", "-"), input=ns, input_label=f"Namespace {self.namespace}"))
        if self.secrets:
            # Applied from stdin so values never reach disk or the printed plan.
            cmds.append(Command(
                self._kubectl("apply", "-f", "-"),
                input=self._secret_manifest(),
                input_label=f"Secret {self._secret_name} ({', '.join(self.secrets)})",
            ))
        cmds.append(Command(self._kubectl("apply", "-f", f"{self.out_path}/k8s.yaml")))
        return cmds

    def _secret_manifest(self) -> str:
        data = {s: os.environ.get(s, "") for s in self.secrets}
        return yaml.safe_dump({
            "apiVersion": "v1", "kind": "Secret",
            "metadata": {"name": self._secret_name, "namespace": self.namespace},
            "stringData": data,
        })

    def status_commands(self) -> list[Command]:
        return [Command(self._kubectl("get", "deploy,svc,pods", "-l", f"app={self.name}"))]

    def destroy_commands(self) -> list[Command]:
        cmds = [Command(self._kubectl("delete", "-f", f"{self.out_path}/k8s.yaml", "--ignore-not-found"))]
        if self.secrets:
            cmds.append(Command(self._kubectl("delete", "secret", self._secret_name, "--ignore-not-found")))
        return cmds
