"""Validate the suite itself before trusting its verdicts.

1. **A/A**: the same code under two labels.  Reports the share of
   (metric, scenario) cells flagged better/worse.  This is the false-positive
   rate under real machine noise; it should be near alpha, and the observed
   per-metric CV tells you the minimum detectable effect on this machine.
2. **Injected regression**: the same code, but one side sleeps a known amount
   per turn (``inject_ms``).  The suite must flag the framework-added-latency
   regression and must not flag correctness.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

from . import report as R, runner, scenarios as S, source
from . import cli


def run(a) -> int:
    repo = source.repo_root()
    out = Path(tempfile.mkdtemp(prefix="hopeval-selftest-"))
    snaps: dict = {}
    base = cli.parse_contestant("A=raw", out, repo, snaps)
    same = cli.parse_contestant("B=raw", out, repo, snaps)
    slow = cli.parse_contestant("C=raw:inject_ms=5", out, repo, snaps)
    scns = S.resolve(["npc-burst"])
    trials = runner.execute([base, same, slow], scns, reps=a.reps, warmup=1, seed=7, out_dir=out)
    an = R.analyse(trials, "B")
    cmp_aa = an["scenarios"]["npc-burst"]["comparisons"]["A"]
    cmp_reg = an["scenarios"]["npc-burst"]["comparisons"]["C"]
    flagged = [r for r in cmp_aa if r["verdict"] in ("improved", "regressed")]
    print("\n== A/A (identical code) ==")
    for r in cmp_aa:
        if r["metric"] in R.HEADLINE:
            print(f"  {r['metric']:<24} {r['pct']:+6.1f}% CI[{r['ci_lo']:+.1f},{r['ci_hi']:+.1f}] {r['verdict']}")
    print(f"  false flags: {len(flagged)} of {len(cmp_aa)} metrics")
    print("\n== Injected +5ms per turn (B has no delay, C has) ==")
    hit = [r for r in cmp_reg if r["metric"] in ("added_p50", "e2e_p50") and r["verdict"] == "improved"]
    for r in cmp_reg:
        if r["metric"] in ("added_p50", "e2e_p50", "turns_per_s", "exact_match"):
            print(f"  {r['metric']:<24} {r['pct']:+6.1f}% CI[{r['ci_lo']:+.1f},{r['ci_hi']:+.1f}] {r['verdict']}")
    ok = not [r for r in flagged if r["metric"] in R.HEADLINE] and len(hit) >= 1
    print("\nSELFTEST", "PASS" if ok else "FAIL", f"(results in {out})")
    return 0 if ok else 1
