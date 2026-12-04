"""Orchestrates trials: fresh server + fresh worker subprocess per trial,
randomised (Latin-square) contestant order per repetition, discarded warmup
trials, incremental JSONL output."""

from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from . import scenarios as S
from .worker import MARK

PKG_DIR = Path(__file__).resolve().parent.parent  # the evals/ directory


@dataclass
class Contestant:
    label: str
    framework: str  # adapter module name
    python: str
    pythonpath: list[str] = field(default_factory=list)
    copts: dict = field(default_factory=dict)
    source: dict | None = None  # snapshot description for hoppers variants

    def supports(self, scn: S.Scenario) -> bool:
        if self.framework == "crewai" and (scn.turns > 1 or scn.recall):
            return False
        return True


UPSTREAM: dict = {}  # set by the CLI for --backend ollama: {"url":..., "model":...}


def _server_cmd(scn: S.Scenario, seed: int) -> list[str]:
    cmd = [sys.executable, "-m", "hopeval.server", "--port", "0", "--seed", str(seed),
           "--tools-per-turn", str(scn.tools_per_turn)]
    if UPSTREAM:
        cmd += ["--upstream", UPSTREAM["url"], "--upstream-model", UPSTREAM["model"]]
    elif scn.latency:
        cmd += ["--latency", json.dumps(scn.latency)]
    return cmd


def run_trial(c: Contestant, scn: S.Scenario, seed: int, timeout: float = 900) -> dict:
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([*c.pythonpath, str(PKG_DIR)]),
           "PYTHONHASHSEED": "0", "OPENAI_API_KEY": "sk-mock", "NO_PROXY": "127.0.0.1,localhost",
           "no_proxy": "127.0.0.1,localhost"}
    for k in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy", "ALL_PROXY", "all_proxy"):
        env.pop(k, None)
    srv = subprocess.Popen(_server_cmd(scn, seed), cwd=PKG_DIR, env={**env, "PYTHONPATH": str(PKG_DIR)},
                           stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    t_start = time.time()
    try:
        line = srv.stdout.readline()  # type: ignore[union-attr]
        if not line.startswith("PORT"):
            raise RuntimeError(f"mock server failed to start: {line!r}")
        port = int(line.split()[1])
        cmd = [c.python, "-m", "hopeval.worker", "--framework", c.framework,
               "--scenario-json", json.dumps(scn.to_dict()), "--seed", str(seed),
               "--copts", json.dumps(c.copts), "--base-url", f"http://127.0.0.1:{port}"]
        load0 = os.getloadavg()[0]
        p = subprocess.run(cmd, cwd=PKG_DIR, env=env, capture_output=True, text=True, timeout=timeout)
        rec: dict = {"returncode": p.returncode, "t_start": t_start, "load_avg_1m": load0}
        out = [ln for ln in p.stdout.splitlines() if ln.startswith(MARK)]
        if p.returncode == 0 and out:
            rec.update(json.loads(out[-1][len(MARK):]))
        else:
            rec["error"] = (p.stderr or p.stdout)[-1500:]
        return rec
    except subprocess.TimeoutExpired:
        return {"returncode": -1, "error": f"timeout after {timeout}s", "t_start": t_start}
    finally:
        srv.kill()
        srv.wait()


def execute(
    contestants: list[Contestant],
    scns: list[S.Scenario],
    *,
    reps: int,
    warmup: int,
    seed: int,
    out_dir: Path,
    log=print,
) -> list[dict]:
    """Run everything, appending each trial to ``out_dir/trials.jsonl``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    f = open(out_dir / "trials.jsonl", "a")
    rng = random.Random(seed)
    trials: list[dict] = []

    def record(c, scn, rep, s, is_warm, order):
        t0 = time.perf_counter()
        r = run_trial(c, scn, s)
        row = {"scenario": scn.name, "contestant": c.label, "rep": rep, "seed": s,
               "warmup": is_warm, "order": order, "elapsed_s": time.perf_counter() - t0, **r}
        f.write(json.dumps(row) + "\n")
        f.flush()
        status = "ok" if r.get("returncode") == 0 else "CRASH"
        m = r.get("metrics", {})
        log(f"  {'warm' if is_warm else f'rep{rep}':>5} {scn.name:<18} {c.label:<16} {status} "
            f"{m.get('turns_per_s', float('nan')):8.1f} turns/s  em={m.get('exact_match', float('nan')):.3f}")
        if status == "CRASH":
            log("      " + (r.get("error") or "")[-300:].replace("\n", "\n      "))
        trials.append(row)

    for scn in scns:
        active = [c for c in contestants if c.supports(scn)]
        skipped = [c.label for c in contestants if not c.supports(scn)]
        log(f"[{scn.name}] {scn.description}" + (f"  (skipped: {', '.join(skipped)})" if skipped else ""))
        for w in range(warmup):
            for c in active:
                record(c, scn, -1 - w, seed + 10_000 + w, True, 0)
        for rep in range(reps):
            order = active[:]
            rng.shuffle(order)  # randomised order per rep cancels drift / position effects
            for i, c in enumerate(order):
                record(c, scn, rep, seed + rep, False, i)
    f.close()
    return trials
