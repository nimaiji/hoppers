"""Deployment helpers: pick an environment, then deploy.

>>> from hoppers.deploy import Docker
>>> target = Docker(app="myproject.agents:app", port=8000)
>>> print(target.plan())   # nothing is changed
>>> target.deploy()        # asks to confirm, then builds and runs
"""

from hoppers.deploy._base import Command, DeployError, Plan, Target
from hoppers.deploy.compose import Compose
from hoppers.deploy.docker import Docker
from hoppers.deploy.kubernetes import Kubernetes

TARGETS = {"docker": Docker, "compose": Compose, "kubernetes": Kubernetes, "k8s": Kubernetes}

__all__ = ["Docker", "Compose", "Kubernetes", "Target", "Plan", "Command", "DeployError", "TARGETS"]
