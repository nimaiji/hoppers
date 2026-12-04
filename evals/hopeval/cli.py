"""Command line: ``python evals/bench.py <command>``.

  run        run contestants on a suite, write results, print the report
  report     regenerate the report from a results directory
  selftest   validate the suite itself: A/A false-positive rate + injected-regression power
  list       list scenarios and contestants
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from . import env as envmod
from . import report as R
from . import runner, scenarios as S, source

EVALS = Path(__file__).resolve().parent.parent
BUILTIN = ["hoppers", "raw", "langgraph", "openai_agents", "autogen", "crewai"]


def py_for(framework: str) -> str:
    if framework in ("hoppers", "raw"):
        return sys.executable
    p = EVALS / "envs" / framework / "bin" / "python"
    if not p.exists():
        raise SystemExit(f"missing venv for {framework}: run evals/setup_envs.sh {framework}")
    return str(p)


def parse_contestant(spec: str, out: Path, repo: Path, snaps: dict) -> runner.Contestant:
    """``label=framework@SOURCE:k=v,k=v`` or just a built-in name."""
    label, _, rest = spec.partition("=")
    if not rest:
        label, rest = spec, spec
    # Options follow the last ':' only when they look like k=v (so "git:REV" stays a source).
    opts = ""
    head, sep, tail = rest.rpartition(":")
    if sep and "=" in tail:
        rest, opts = head, tail
    fw, _, src = rest.partition("@")
    if fw not in BUILTIN:
        raise SystemExit(f"unknown framework {fw!r}; choose from {BUILTIN}")
    copts = {}
    for kv in filter(None, opts.split(",")):
        k, _, v = kv.partition("=")
        copts[k] = json.loads(v) if v[:1] in "0123456789-[{tf\"n" else v
    c = runner.Contestant(label, fw, py_for(fw), copts=copts)
    if fw == "hoppers":
        src = src or "current"
        if src not in snaps:  # snapshot each distinct source once
            snaps[src] = source.snapshot(src, out / "snapshots" / f"src{len(snaps)}", repo)
        c.source = snaps[src]
        c.pythonpath = [snaps[src]["path"]]
    return c


def cmd_run(a) -> int:
    repo = Path(a.repo).resolve() if a.repo else source.repo_root()
    run_id = a.name or time.strftime("%Y%m%d-%H%M%S")
    out = Path(a.out or EVALS / "results") / run_id
    out.mkdir(parents=True, exist_ok=True)
    snaps: dict = {}
    specs = a.contestants.split(",") if a.contestants else BUILTIN
    cs = [parse_contestant(s, out, repo, snaps) for s in specs] if not a.hoppers_only else []
    if a.extra:
        cs += [parse_contestant(s, out, repo, snaps) for s in a.extra]
    scns = S.resolve(a.suite if not a.scenarios else a.scenarios)
    backend = {"kind": "mock"}
    if a.backend == "ollama":
        runner.UPSTREAM.update(url=a.ollama_url.rstrip("/") + "/v1", model=a.model)
        backend = {"kind": "ollama", "model": a.model, **envmod.ollama_info(a.ollama_url)}
        # real-model quality is judged on the same protocol; keep runs small
        scns = [__import__("dataclasses").replace(s, sessions=min(s.sessions, a.real_sessions),
                latency=None, tool_ms=s.tool_ms,
                instr_words=min(s.instr_words, 40), session_words=min(s.session_words, 10)) for s in scns]
    ref = a.ref or cs[0].label
    meta = {"run_id": run_id, "started_at": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
            "suite": a.suite, "scenarios": [s.to_dict() for s in scns], "reps": a.reps,
            "warmup": a.warmup, "backend": backend, "seed": a.seed, "reference": ref,
            "contestants": [{"label": c.label, "framework": c.framework, "copts": c.copts,
                             "python": c.python, "source": c.source} for c in cs],
            "env": envmod.collect(repo, EVALS / "envs"), "argv": sys.argv}
    (out / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
    print(f"results: {out}\n")
    print("Tip: close other heavy apps; trials run strictly one at a time.\n")
    trials = runner.execute(cs, scns, reps=a.reps, warmup=a.warmup, seed=a.seed, out_dir=out)
    return finish(out, trials, meta, ref, a)


def finish(out: Path, trials, meta, ref, a) -> int:
    prices = tuple(float(x) for x in a.price.split(",")) if getattr(a, "price", None) else None
    meta["prices_usd_per_mtok"] = prices
    R.add_cost(trials, prices)
    versions = {}
    for t in trials:
        if t.get("framework_version"):
            versions[t["contestant"]] = {"version": t["framework_version"], "module": t.get("module_file")}
    meta["framework_versions"] = versions
    an = R.analyse(trials, ref, alpha=a.alpha, margin_scale=a.margin_scale)
    md = R.render_md(an, meta, trials)
    (out / "report.md").write_text(md)
    (out / "analysis.json").write_text(json.dumps(an, indent=2, default=str))
    print("\n" + md.split("## Environment")[0])
    print(f"Full report: {out/'report.md'}")
    if an["gates"] or an["crashes"]:
        return 1
    return 0


def cmd_report(a) -> int:
    out = Path(a.dir)
    meta = json.loads((out / "meta.json").read_text())
    trials = [json.loads(ln) for ln in (out / "trials.jsonl").read_text().splitlines() if ln.strip()]
    return finish(out, trials, meta, a.ref or meta["reference"], a)


def cmd_list(a) -> int:
    for n, s in S.REGISTRY.items():
        print(f"{n:<18} {s.description}")
    print("\nsuites:", {k: len(v) for k, v in S.SUITES.items()})
    print("frameworks:", BUILTIN)
    return 0


def cmd_selftest(a) -> int:
    from . import selftest
    return selftest.run(a)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="bench.py", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--alpha", type=float, default=0.05)
        p.add_argument("--margin-scale", type=float, default=1.0,
                       help="multiply practical-significance margins (e.g. 2 = more tolerant)")
        p.add_argument("--price", help="USD per Mtok: uncached_in,cached_in,out (adds a cost metric)")

    r = sub.add_parser("run")
    r.add_argument("--suite", default="smoke", help="smoke|standard|scaling|full")
    r.add_argument("--scenarios", help="comma list, overrides --suite")
    r.add_argument("--contestants", help=f"comma list; default all of {BUILTIN}. "
                   "Form: label=framework@SOURCE:opt=v (SOURCE: current|git:REV|dir)")
    r.add_argument("--extra", nargs="*", help="additional contestant specs (e.g. a second Hoppers version)")
    r.add_argument("--hoppers-only", action="store_true", help="only --extra contestants")
    r.add_argument("--ref", help="reference contestant label (default: first)")
    r.add_argument("--reps", type=int, default=10)
    r.add_argument("--warmup", type=int, default=1)
    r.add_argument("--seed", type=int, default=1)
    r.add_argument("--backend", choices=["mock", "ollama"], default="mock",
                   help="mock: deterministic server (default). ollama: proxy a real local model")
    r.add_argument("--model", default="llama3.2", help="model name for --backend ollama")
    r.add_argument("--ollama-url", default="http://localhost:11434")
    r.add_argument("--real-sessions", type=int, default=12,
                   help="cap sessions per scenario for real-model runs")
    r.add_argument("--name"); r.add_argument("--out"); r.add_argument("--repo")
    common(r)
    r.set_defaults(fn=cmd_run)

    p = sub.add_parser("report"); p.add_argument("dir"); p.add_argument("--ref")
    common(p); p.set_defaults(fn=cmd_report)
    sub.add_parser("list").set_defaults(fn=cmd_list)
    st = sub.add_parser("selftest")
    st.add_argument("--reps", type=int, default=12)
    st.set_defaults(fn=cmd_selftest)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
