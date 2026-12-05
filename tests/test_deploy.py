import pytest
import yaml

from hoppers.deploy import Compose, DeployError, Docker, Kubernetes
from hoppers.deploy.cli import main


class Recorder:
    def __init__(self):
        self.commands = []

    def __call__(self, cmd):
        self.commands.append(cmd)
        return "ok"


APP = "myproject.agents:app"


def test_invalid_settings():
    with pytest.raises(DeployError):
        Docker(app="no-colon")
    with pytest.raises(DeployError):
        Docker(app=APP, name="Bad_Name")
    with pytest.raises(DeployError):
        Docker(app=APP, port=0)


def test_docker_plan_and_dockerfile():
    t = Docker(app=APP, port=9000, env={"A": "1"}, secrets=("KEY",))
    plan = t.plan()
    assert "Dockerfile" in plan.files
    assert '"hoppers", "serve", "myproject.agents:app"' in plan.files["Dockerfile"]
    run = " ".join(plan.commands[-1].argv)
    assert "-p 9000:9000" in run and "-e A=1" in run and "-e KEY" in run
    assert "secret-value" not in str(plan)


def test_docker_deploy_runs_commands_and_writes_files(tmp_path, monkeypatch):
    monkeypatch.setenv("KEY", "secret-value")
    rec = Recorder()
    t = Docker(app=APP, secrets=("KEY",), context=tmp_path, runner=rec)
    t.deploy(yes=True)
    assert (tmp_path / "deploy" / "Dockerfile").exists()
    assert [c.argv[1] for c in rec.commands] == ["build", "rm", "run"]
    assert not any("secret-value" in " ".join(c.argv) for c in rec.commands)


def test_deploy_requires_confirmation_and_secrets(tmp_path, monkeypatch):
    rec = Recorder()
    t = Docker(app=APP, context=tmp_path, runner=rec)
    with pytest.raises(DeployError, match="cancelled"):
        t.deploy(confirm=lambda text: False)
    assert rec.commands == []
    s = Docker(app=APP, secrets=("MISSING_X",), context=tmp_path, runner=rec)
    monkeypatch.delenv("MISSING_X", raising=False)
    with pytest.raises(DeployError, match="MISSING_X"):
        s.deploy(yes=True)


def test_compose_service():
    t = Compose(app=APP, replicas=2)
    doc = yaml.safe_load(t.files()["compose.yml"])
    assert set(doc["services"]) == {"hoppers"}
    assert doc["services"]["hoppers"]["deploy"]["replicas"] == 2
    assert doc["services"]["hoppers"]["ports"] == ["8000:8000"]
    assert t.deploy_commands()[0].argv[-3:] == ("up", "-d", "--build")


def test_kubernetes_manifests_and_secret(monkeypatch):
    monkeypatch.setenv("KEY", "secret-value")
    t = Kubernetes(app=APP, namespace="prod", registry="ghcr.io/me", secrets=("KEY",))
    docs = list(yaml.safe_load_all(t.files()["k8s.yaml"]))
    kinds = [(d["kind"], d["metadata"]["name"]) for d in docs]
    assert kinds == [("Deployment", "hoppers"), ("Service", "hoppers")]
    main_c = docs[0]["spec"]["template"]["spec"]["containers"][0]
    assert main_c["image"] == "ghcr.io/me/hoppers:latest"
    assert main_c["readinessProbe"]["httpGet"]["path"] == "/readyz"
    plan = t.plan()
    assert "secret-value" not in str(plan)
    secret_cmd = [c for c in plan.commands if c.input and "Secret" in c.input][0]
    assert "secret-value" in secret_cmd.input
    assert any(c.argv[:2] == ("docker", "push") for c in plan.commands)
    assert "secret-value" not in t.files()["k8s.yaml"]


def test_status_and_destroy():
    rec = Recorder()
    k = Kubernetes(app=APP, runner=rec)
    k.status(); k.destroy()
    assert rec.commands[0].argv[:4] == ("kubectl", "-n", "default", "get")
    assert "delete" in rec.commands[1].argv


def test_cli_plan_and_render(tmp_path, capsys):
    assert main(["plan", "compose", APP]) == 0
    assert "compose.yml" in capsys.readouterr().out
    assert main(["render", "kubernetes", APP, "--context", str(tmp_path)]) == 0
    assert (tmp_path / "deploy" / "k8s.yaml").exists()
    assert main(["plan", "docker", "bad"]) == 1
