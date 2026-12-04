"""Environment metadata recorded with every run."""

from __future__ import annotations

import hashlib
import os
import platform
import subprocess
import sys
import urllib.request
import json
from importlib import metadata
from pathlib import Path


def _run(cmd: list[str], cwd: str | None = None) -> str:
    try:
        return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:  # noqa: BLE001
        return ""


def sha256_files(paths: list[Path], root: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(paths):
        h.update(str(p.relative_to(root)).encode())
        h.update(p.read_bytes())
    return h.hexdigest()[:16]


def collect(repo: Path | None = None, envs_dir: Path | None = None) -> dict:
    info: dict = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": sys.version.split()[0],
        "cpu_count": os.cpu_count(),
        "load_avg_1m": os.getloadavg()[0] if hasattr(os, "getloadavg") else None,
    }
    if sys.platform == "darwin":
        info["cpu_model"] = _run(["sysctl", "-n", "machdep.cpu.brand_string"])
        mem = _run(["sysctl", "-n", "hw.memsize"])
        info["mem_gb"] = round(int(mem) / 2**30, 1) if mem.isdigit() else None
        info["power"] = _run(["pmset", "-g", "batt"]).splitlines()[0:1]
    if repo and (repo / ".git").exists():
        info["git_rev"] = _run(["git", "rev-parse", "--short", "HEAD"], str(repo)) or "(no commits)"
        info["git_dirty"] = bool(_run(["git", "status", "--porcelain"], str(repo)))
    for pkg in ("httpx", "pyzmq", "pyyaml", "numpy"):
        try:
            info[f"pkg_{pkg}"] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            pass
    if envs_dir and envs_dir.exists():
        fw = {}
        for d in sorted(envs_dir.iterdir()):
            f = d / "freeze.txt"
            if f.exists():
                fw[d.name] = hashlib.sha256(f.read_bytes()).hexdigest()[:12]
        info["framework_env_freeze_hashes"] = fw
    return info


def ollama_info(base: str = "http://localhost:11434") -> dict:
    out = {}
    try:
        with urllib.request.urlopen(base + "/api/version", timeout=3) as r:
            out["version"] = json.loads(r.read()).get("version")
        with urllib.request.urlopen(base + "/api/tags", timeout=3) as r:
            out["models"] = {m["name"]: m.get("digest", "")[:12] for m in json.loads(r.read()).get("models", [])}
    except Exception:  # noqa: BLE001
        pass
    return out
