"""Statistical analysis + Markdown/JSON report.

Comparison direction: for every metric we report the change of the
*reference* contestant (default: hoppers) relative to each *baseline*
contestant, oriented so that "improved" always means the reference is better.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import stats


@dataclass(frozen=True)
class Metric:
    key: str
    label: str
    unit: str
    higher_better: bool
    margin: float = 5.0  # practical-significance margin, percent
    family: str = "perf"  # perf | cost | quality | resource
    gate: bool = False


METRICS: list[Metric] = [
    Metric("turns_per_s", "Throughput", "turns/s", True),
    Metric("wall_s", "Wall time", "s", False),
    Metric("e2e_p50", "Turn latency p50", "ms", False),
    Metric("e2e_p99", "Turn latency p99", "ms", False),
    Metric("added_p50", "Framework-added latency p50", "ms", False),
    Metric("added_p99", "Framework-added latency p99", "ms", False),
    Metric("first_turn_ms", "Cold first turn", "ms", False, 10.0),
    Metric("import_s", "Import time", "s", False, 10.0, "resource"),
    Metric("cpu_ms_per_turn", "CPU per turn", "ms", False, 5.0, "resource"),
    Metric("peak_rss_mb", "Peak RSS", "MB", False, 5.0, "resource"),
    Metric("loop_lag_p99", "Event-loop lag p99", "ms", False, 10.0, "resource"),
    Metric("llm_calls_per_turn", "LLM calls per turn", "calls", False, 1.0, "cost"),
    Metric("prompt_tokens_per_turn", "Prompt tokens per turn", "tok", False, 1.0, "cost"),
    Metric("uncached_tokens_per_turn", "Uncached prompt tokens per turn", "tok", False, 1.0, "cost"),
    Metric("cache_hit_rate", "Prefix-cache hit rate", "frac", True, 1.0, "cost"),
    Metric("cost_per_1k_turns", "Cost per 1k turns", "USD", False, 1.0, "cost"),
    Metric("exact_match", "Exact-match correctness", "frac", True, 0.0, "quality", gate=True),
    Metric("failed_turns", "Crashed turns", "turns", False, 0.0, "quality", gate=True),
]
M_BY_KEY = {m.key: m for m in METRICS}
PRIMARY = ["turns_per_s", "e2e_p50", "e2e_p99"]  # Holm family (3 tests)
HEADLINE = ["turns_per_s", "e2e_p50", "e2e_p99", "added_p50", "cpu_ms_per_turn",
            "prompt_tokens_per_turn", "cache_hit_rate", "exact_match"]


def _fmt(v: float, unit: str = "") -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "–"
    a = abs(v)
    s = f"{v:,.0f}" if a >= 1000 else f"{v:.1f}" if a >= 100 else f"{v:.2f}" if a >= 1 else f"{v:.3f}"
    return s


def add_cost(trials: list[dict], prices: tuple[float, float, float] | None) -> None:
    """prices = USD per million (uncached input, cached input, output) tokens."""
    if not prices:
        return
    pin, pc, po = prices
    for t in trials:
        m = t.get("metrics")
        if not m or not m.get("turns"):
            continue
        unc = m["prompt_tokens"] - m["cached_tokens"]
        usd = (unc * pin + m["cached_tokens"] * pc + m["output_tokens"] * po) / 1e6
        m["cost_per_1k_turns"] = usd / m["turns"] * 1000


def index(trials: list[dict]) -> dict:
    """{scenario: {contestant: {rep: metrics}}} for good, non-warmup trials."""
    idx: dict = defaultdict(lambda: defaultdict(dict))
    for t in trials:
        if t.get("warmup") or t.get("returncode") != 0 or "metrics" not in t:
            continue
        idx[t["scenario"]][t["contestant"]][t["rep"]] = t["metrics"]
    return idx


def compare_pair(idx, scn: str, ref: str, base: str, m: Metric, alpha=0.05, margin_mult=1.0):
    ra, rb = idx[scn].get(base, {}), idx[scn].get(ref, {})
    reps = sorted(set(ra) & set(rb))
    a = [ra[r].get(m.key) for r in reps]
    b = [rb[r].get(m.key) for r in reps]
    pairs = [(x, y) for x, y in zip(a, b) if x is not None and y is not None
             and not (isinstance(x, float) and math.isnan(x)) and not (isinstance(y, float) and math.isnan(y))]
    if len(pairs) < 2:
        return None
    a, b = zip(*pairs)
    seed = abs(hash((scn, ref, base, m.key))) % 2**31
    if np.allclose(a, b):
        c = stats.Comparison("paired-diff", len(a), len(b), float(np.median(a)), float(np.median(b)),
                             0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0)
    else:
        c = stats.paired_compare(a, b, alpha=alpha, seed=seed)
    return c


def analyse(trials: list[dict], ref: str, alpha: float = 0.05, margin_scale: float = 1.0) -> dict:
    idx = index(trials)
    out: dict = {"ref": ref, "alpha": alpha, "scenarios": {}, "gates": [], "crashes": []}
    for t in trials:
        if not t.get("warmup") and t.get("returncode") != 0:
            out["crashes"].append({k: t.get(k) for k in ("scenario", "contestant", "rep", "error")})
    for scn, per in idx.items():
        sc: dict = {"contestants": {}, "comparisons": {}}
        for c, reps in per.items():
            sc["contestants"][c] = {
                m.key: stats.summarize([r.get(m.key) for r in reps.values() if r.get(m.key) is not None])
                for m in METRICS
            }
        if ref in per:
            for base in per:
                if base == ref:
                    continue
                rows = []
                for m in METRICS:
                    c = compare_pair(idx, scn, ref, base, m)
                    if c is not None:
                        rows.append([m, c])
                # Holm over the 3 pre-declared primary metrics only; the rest are
                # secondary and keep their raw p (a Holm over many correlated
                # metrics cannot reach p<0.05 at 8 reps: min exact p = 2/2^8).
                head = [i for i, (m, _c) in enumerate(rows) if m.key in PRIMARY]
                padj = [c.p for _m, c in rows]
                for i, v in zip(head, stats.holm([rows[i][1].p for i in head])):
                    padj[i] = v
                res = []
                for (m, c), p in zip(rows, padj):
                    v = stats.verdict(c, higher_is_better=m.higher_better,
                                      margin_pct=m.margin * margin_scale, p_adj=p, alpha=alpha)
                    res.append({"metric": m.key, "verdict": v, "p_adj": p, **c.to_dict()})
                    if m.gate and v in (stats.REGRESSED, stats.SLIGHT_WORSE):
                        out["gates"].append(
                            f"{scn}: {ref} is worse than {base} on {m.label} ({c.median_b:.4g} vs {c.median_a:.4g})")
                sc["comparisons"][base] = res
        out["scenarios"][scn] = sc
    out["scaling"] = scaling(idx)
    return out


def scaling(idx) -> dict:
    """Per-contestant scaling exponent of wall time vs session count (group 'scale')."""
    pts = defaultdict(lambda: defaultdict(dict))  # contestant -> rep -> {N: wall}
    for scn, per in idx.items():
        if not scn.startswith("scale-n"):
            continue
        n = float(scn.split("scale-n")[1])
        for c, reps in per.items():
            for rep, m in reps.items():
                pts[c][rep][n] = m["wall_s"]
    res = {}
    for c, reps in pts.items():
        slopes = []
        for rep, d in reps.items():
            if len(d) >= 3:
                xs = sorted(d)
                slopes.append(stats.loglog_slope(xs, [d[x] for x in xs]))
        if slopes:
            res[c] = stats.summarize(slopes)
    return res


# ---------------------------------------------------------------------------
# Markdown
# ---------------------------------------------------------------------------

ICON = {stats.IMPROVED: "✅ better", stats.REGRESSED: "❌ worse", stats.EQUIVALENT: "＝ equivalent",
        stats.SLIGHT_BETTER: "↗ slightly better", stats.SLIGHT_WORSE: "↘ slightly worse",
        stats.INCONCLUSIVE: "? inconclusive"}


def render_md(a: dict, meta: dict, trials: list[dict], headline_only: bool = True) -> str:
    ref = a["ref"]
    L: list[str] = []
    w = L.append
    w(f"# Hoppers evaluation report\n")
    w(f"*Reference: **{ref}**. Run `{meta.get('run_id')}`, {meta.get('started_at')}.*\n")
    n_ok = sum(1 for t in trials if not t.get("warmup") and t.get("returncode") == 0)
    w(f"{n_ok} measured trials, {len([t for t in trials if t.get('warmup')])} warmup trials discarded, "
      f"{len(a['crashes'])} crashed.\n")
    reps = max((t["rep"] for t in trials if not t.get("warmup")), default=-1) + 1
    if reps < 6:
        w(f"> ⚠️ Only {reps} repetitions: a paired exact test cannot reach p<0.05 with fewer than 6, "
          f"so most verdicts will read *inconclusive*. Use `--reps 10` or more for conclusions.\n")
    # --- gates
    w("## Summary\n")
    if a["gates"] or a["crashes"]:
        w("**Gate status: ❌ FAIL**\n")
        for g in a["gates"]:
            w(f"- {g}")
        for c in a["crashes"]:
            w(f"- crash: {c['contestant']} / {c['scenario']} rep {c['rep']}: `{(c['error'] or '')[-120:]}`")
        w("")
    else:
        w("**Gate status: ✅ pass** (no correctness regression versus any baseline, no crashes).\n")
    # --- scoreboard
    tally = defaultdict(lambda: defaultdict(int))
    for scn, sc in a["scenarios"].items():
        for base, rows in sc["comparisons"].items():
            for r in rows:
                if r["metric"] in HEADLINE:
                    tally[base][r["verdict"]] += 1
    if tally:
        w(f"Headline metrics ({', '.join(M_BY_KEY[k].label for k in HEADLINE)}), {ref} vs each baseline, "
          f"counted over scenarios:\n")
        w("| Baseline | better | slightly better | equivalent | slightly worse | worse | inconclusive |")
        w("|---|---|---|---|---|---|---|")
        for base, t in tally.items():
            w(f"| {base} | " + " | ".join(str(t[v]) for v in
              (stats.IMPROVED, stats.SLIGHT_BETTER, stats.EQUIVALENT, stats.SLIGHT_WORSE,
               stats.REGRESSED, stats.INCONCLUSIVE)) + " |")
        w("")
    # --- per scenario
    for scn, sc in a["scenarios"].items():
        w(f"## {scn}\n")
        cont = sc["contestants"]
        w("Median [min–max] over reps:\n")
        keys = ["turns_per_s", "e2e_p50", "e2e_p99", "added_p50", "cpu_ms_per_turn", "peak_rss_mb",
                "prompt_tokens_per_turn", "cache_hit_rate", "exact_match"]
        keys += [k for k in ("cost_per_1k_turns",) if any(cont[c].get(k, {}).get("n") for c in cont)]
        w("| Contestant | n | " + " | ".join(f"{M_BY_KEY[k].label} ({M_BY_KEY[k].unit})" for k in keys) + " |")
        w("|---|---|" + "---|" * len(keys))
        for c, ms in sorted(cont.items(), key=lambda kv: (kv[0] != ref, kv[0])):
            n = max((ms[k].get("n", 0) for k in keys), default=0)
            cells = []
            for k in keys:
                s = ms[k]
                cells.append("–" if not s.get("n") else
                             f"{_fmt(s['median'])} [{_fmt(s['min'])}–{_fmt(s['max'])}]")
            w(f"| {'**'+c+'**' if c == ref else c} | {n} | " + " | ".join(cells) + " |")
        w("")
        for base, rows in sc["comparisons"].items():
            w(f"**{ref} vs {base}** (paired, n={rows[0]['n_a'] if rows else 0} reps; "
              f"change is {ref} relative to {base}, 95% bootstrap CI)\n")
            w("| Metric | " + base + " | " + ref + " | Change | 95% CI | p (Holm) | Verdict |")
            w("|---|---|---|---|---|---|---|")
            for r in rows:
                m = M_BY_KEY[r["metric"]]
                if headline_only and m.family == "resource" and r["metric"] not in ("cpu_ms_per_turn",):
                    continue
                if m.key in ("cost_per_1k_turns",) and r["median_a"] == 0:
                    continue
                w(f"| {m.label} ({m.unit}) | {_fmt(r['median_a'])} | {_fmt(r['median_b'])} | "
                  f"{r['pct']:+.1f}% | [{r['ci_lo']:+.1f}%, {r['ci_hi']:+.1f}%] | {r['p_adj']:.3g} | "
                  f"{ICON[r['verdict']]} |")
            w("")
    if a.get("scaling"):
        w("## Scaling\n")
        w("Exponent *b* of wall time ∝ N^b over N ∈ {10, 50, 200, 1000} sessions "
          "(per-rep log-log fit; 1.0 = linear total work, below 1 = more concurrency is being absorbed):\n")
        w("| Contestant | b median | min–max |\n|---|---|---|")
        for c, s in a["scaling"].items():
            w(f"| {c} | {s['median']:.2f} | {s['min']:.2f}–{s['max']:.2f} |")
        w("")
    w("## How to read this\n")
    w("- A *trial* is one fresh subprocess running one scenario against a fresh deterministic mock server; "
      "statistics operate on per-trial values. Contestants run in randomised order within each repetition and "
      "share the repetition's seed, so comparisons are paired.\n"
      "- *Change* is the reference vs baseline, 95% bootstrap CI over reps; p is a sign-flip permutation test "
      "on per-rep log ratios, Holm-adjusted over the three primary metrics (throughput, latency p50, p99), raw for the rest.\n"
      "- Verdicts need the whole CI beyond the practical-significance margin (5% for timing, 1% for tokens): "
      "*better/worse* = CI beyond margin and p<0.05; *equivalent* = CI inside ±margin; "
      "*slightly* = significant but within margin; *inconclusive* = need more reps.\n"
      "- *Framework-added latency* = turn latency minus the simulated server's own service and queue time and "
      "the tool's own sleep; it isolates what the framework itself costs.\n")
    w("## Environment\n")
    w("```json\n" + json.dumps(meta, indent=2, default=str) + "\n```")
    return "\n".join(L)
