"""One trial in one subprocess: import a framework, run one scenario, print JSON.

stdlib + the framework under test only (no numpy), so every framework's
isolated venv can run it.  The last stdout line is ``@@RESULT@@ {json}``.

    python -m hopeval.worker --framework hoppers --scenario-json '{...}' \
        --seed 1 --base-url http://127.0.0.1:PORT
"""

from __future__ import annotations

import argparse
import asyncio
import gc
import hashlib
import importlib
import json
import math
import os
import resource
import sys
import time
import urllib.request
from dataclasses import replace
from importlib import metadata

from . import policy
from .scenarios import Scenario, turn_text

MARK = "@@RESULT@@ "


def pct(xs: list[float], q: float) -> float:
    if not xs:
        return float("nan")
    s = sorted(xs)
    k = (len(s) - 1) * q / 100
    lo, hi = math.floor(k), math.ceil(k)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def dist(prefix: str, xs: list[float], scale: float = 1000.0) -> dict[str, float]:
    if not xs:
        return {}
    return {
        f"{prefix}_p50": pct(xs, 50) * scale,
        f"{prefix}_p90": pct(xs, 90) * scale,
        f"{prefix}_p99": pct(xs, 99) * scale,
        f"{prefix}_mean": sum(xs) / len(xs) * scale,
        f"{prefix}_max": max(xs) * scale,
    }


def tool_fails(key: str, rate: float) -> bool:
    if rate <= 0:
        return False
    h = int.from_bytes(hashlib.sha256(f"fail|{key}".encode()).digest()[:4], "big")
    return (h / 2**32) < rate


def peak_rss_mb() -> float:
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / (1024 * 1024) if sys.platform == "darwin" else r / 1024


def http_json(url: str, method: str = "GET") -> dict:
    req = urllib.request.Request(url, method=method, data=b"" if method == "POST" else None)
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read())


class ToolCtx:
    """Shared by all adapters: the one ``lookup`` implementation."""

    def __init__(self, scn: Scenario, seed: int):
        self.scn, self.seed = scn, seed
        self.slept: dict[str, float] = {}
        self.calls = 0

    def fails(self, key: str) -> bool:
        return tool_fails(key, self.scn.tool_fail_rate)

    async def lookup(self, key: str) -> str:
        """Look up the value stored for a key."""
        self.calls += 1
        base = key.split(".")[0]
        if self.scn.tool_ms:
            j = policy.rng_for(self.seed, "tool", key).lognormvariate(0.0, 0.15)
            d = self.scn.tool_ms * j / 1000.0
            self.slept[base] = self.slept.get(base, 0.0) + d
            await asyncio.sleep(d)
        if self.fails(key):
            return "ERROR: lookup failed"
        return f"VALUE:{policy.value_for(key)}"


async def loop_lag_monitor(stop: asyncio.Event, out: list[float], interval=0.005):
    while not stop.is_set():
        t = time.perf_counter()
        await asyncio.sleep(interval)
        out.append(max(0.0, time.perf_counter() - t - interval))


async def run(args) -> dict:
    scn = Scenario.from_dict(json.loads(args.scenario_json))
    copts = json.loads(args.copts or "{}")
    inject = float(copts.pop("inject_ms", 0.0)) / 1000.0  # synthetic overhead (suite self-test)
    if copts:
        scn = replace(scn, fw_opts={**scn.fw_opts, **copts})
    t0 = time.perf_counter()
    mod = importlib.import_module(f"hopeval.adapters.{args.framework}")
    import_s = time.perf_counter() - t0

    tools = ToolCtx(scn, args.seed)
    ad = mod.Adapter()
    t0 = time.perf_counter()
    await ad.setup(scn, args.base_url, tools, args.seed)
    setup_s = time.perf_counter() - t0

    async def one_session(sid: str, role: int, n_turns: int, recall: bool, rec: list | None):
        ctx = await ad.new_session(sid, role)
        for t in range(n_turns + (1 if recall else 0)):
            is_recall = recall and t == n_turns
            text, tag = turn_text(sid, t if not is_recall else t, is_recall)
            if is_recall:
                expect = f"RECALLED key=s{sid}t0"
            else:
                expect = policy.expected_answer(
                    tag, scn.tools_per_turn,
                    {tag if j == 0 else f"{tag}.{j}" for j in range(scn.tools_per_turn)
                     if tools.fails(tag if j == 0 else f"{tag}.{j}")},
                )
            t_start = time.perf_counter()
            err = None
            try:
                if inject:
                    await asyncio.sleep(inject)
                got = await ad.run_turn(ctx, text)
            except Exception as e:  # noqa: BLE001
                got, err = "", f"{type(e).__name__}: {e}"[:200]
            dt = time.perf_counter() - t_start
            if rec is not None:
                rec.append({"tag": tag, "e2e": dt, "ok": (got or "").strip() == expect,
                            "err": err, "got": (got or "")[:80]})

    # ---- warmup (unrecorded; server stats reset afterwards) -----------------
    ws = [one_session(f"w{i}", i % scn.roles, 1, False, None) for i in range(scn.warmup_sessions)]
    await asyncio.gather(*ws)
    http_json(args.base_url + "/reset", "POST")
    tools.slept.clear()
    tools.calls = 0
    if hasattr(ad, "reset_counters"):
        ad.reset_counters()

    # ---- measured run ---------------------------------------------------------
    gc.collect()
    rec: list[dict] = []
    stop = asyncio.Event()
    lag: list[float] = []
    mon = asyncio.create_task(loop_lag_monitor(stop, lag))
    rss0 = peak_rss_mb()
    cpu0 = time.process_time()
    sem = asyncio.Semaphore(scn.concurrency) if scn.concurrency else None

    async def guarded(i: int):
        sid = f"{i:05d}"
        if sem is None:
            await one_session(sid, i % scn.roles, scn.turns, scn.recall, rec)
        else:
            async with sem:
                await one_session(sid, i % scn.roles, scn.turns, scn.recall, rec)

    w0 = time.perf_counter()
    await asyncio.gather(*(guarded(i) for i in range(scn.sessions)))
    wall = time.perf_counter() - w0
    cpu = time.process_time() - cpu0
    stop.set()
    await mon
    extra = {}
    if hasattr(ad, "extra_metrics"):
        extra = ad.extra_metrics()
    await ad.close()

    # ---- server-side accounting (identical across frameworks) --------------
    st = http_json(args.base_url + "/stats")
    log = st["log"]
    per_key_server: dict[str, float] = {}
    for e in log:
        per_key_server[e["key"]] = per_key_server.get(e["key"], 0.0) + e["service_s"] + e["slot_wait_s"]
    added = []
    for r in rec:
        if r["err"] is None:
            ideal = per_key_server.get(r["tag"], 0.0) + tools.slept.get(r["tag"], 0.0)
            added.append(max(0.0, r["e2e"] - ideal))
    n = len(rec)
    ok = sum(1 for r in rec if r["ok"])
    prompt = sum(e["prompt_tokens"] for e in log)
    cached = sum(e["cached_tokens"] for e in log)
    m = {
        "wall_s": wall,
        "turns": n,
        "turns_per_s": n / wall if wall else float("nan"),
        "cpu_s": cpu,
        "cpu_ms_per_turn": cpu * 1000 / n if n else float("nan"),
        "peak_rss_mb": peak_rss_mb(),
        "rss_growth_mb": peak_rss_mb() - rss0,
        "import_s": import_s,
        "setup_s": setup_s,
        "exact_match": ok / n if n else float("nan"),
        "failed_turns": sum(1 for r in rec if r["err"]),
        "llm_calls": len(log),
        "llm_calls_per_turn": len(log) / n if n else float("nan"),
        "prompt_tokens": prompt,
        "prompt_tokens_per_turn": prompt / n if n else float("nan"),
        "cached_tokens": cached,
        "cache_hit_rate": cached / prompt if prompt else 0.0,
        "uncached_tokens_per_turn": (prompt - cached) / n if n else float("nan"),
        "output_tokens": sum(e["output_tokens"] for e in log),
        "server_max_inflight": st.get("max_inflight", 0),
        "tool_calls": tools.calls,
        "first_turn_ms": rec[0]["e2e"] * 1000 if rec else float("nan"),
    }
    m.update(dist("e2e", [r["e2e"] for r in rec if r["err"] is None]))
    m.update(dist("added", added))
    m.update(dist("loop_lag", lag))
    m.update(extra)
    samples = [r["got"] + " | " + str(r["err"]) for r in rec if not r["ok"]][:3]
    dist_name = getattr(mod, "DIST", None)
    try:
        version = metadata.version(dist_name) if dist_name else None
    except metadata.PackageNotFoundError:
        version = None
    return {"metrics": m, "failures_sample": samples, "framework_version": version,
            "module_file": getattr(sys.modules.get(getattr(mod, "MODULE", "")), "__file__", None),
            "python": sys.version.split()[0], "executable": sys.executable}


def _raise_nofile() -> None:
    """5000 concurrent sessions need many sockets; lift the soft fd limit."""
    import resource
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    want = 65536 if hard == resource.RLIM_INFINITY else min(hard, 65536)
    if soft < want:
        try:
            resource.setrlimit(resource.RLIMIT_NOFILE, (want, hard))
        except (ValueError, OSError):
            pass


def main() -> None:
    _raise_nofile()
    ap = argparse.ArgumentParser()
    ap.add_argument("--framework", required=True)
    ap.add_argument("--scenario-json", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--copts", default="{}")
    ap.add_argument("--base-url", required=True)
    args = ap.parse_args()
    os.environ.setdefault("OPENAI_API_KEY", "sk-mock")
    res = asyncio.run(run(args))
    sys.stdout.flush()
    print(MARK + json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
