"""Statistics for A/B benchmark comparison (numpy only, no scipy).

Design notes
------------
* The unit of replication is one *trial*: a fresh subprocess running one
  scenario once.  Trials are independent, so statistics operate on
  per-trial summaries (never on pooled raw samples, which are correlated).
* A/B trials are interleaved and share a seed per repetition, so the primary
  analysis is **paired**: per-rep log ratios, a sign-flip permutation test,
  and a bootstrap CI.  An unpaired path (Mann-Whitney + bootstrap on the
  ratio of medians) covers runs captured at different times.
* Verdicts compare the confidence interval with a practical-significance
  margin, so "statistically significant but 0.4%" is not reported as a win.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from typing import Sequence

import numpy as np

N_BOOT = 10_000
N_PERM = 50_000
EXACT_PERM_MAX_N = 16


# ---------------------------------------------------------------------------
# Descriptives
# ---------------------------------------------------------------------------


def summarize(x: Sequence[float]) -> dict[str, float]:
    a = np.asarray([v for v in x if v is not None and not math.isnan(v)], float)
    if a.size == 0:
        return {"n": 0}
    sd = float(a.std(ddof=1)) if a.size > 1 else 0.0
    mean = float(a.mean())
    return {
        "n": int(a.size),
        "mean": mean,
        "median": float(np.median(a)),
        "sd": sd,
        "cv": sd / mean if mean else float("nan"),
        "min": float(a.min()),
        "max": float(a.max()),
        "q1": float(np.percentile(a, 25)),
        "q3": float(np.percentile(a, 75)),
    }


def percentile(x: Sequence[float], q: float) -> float:
    a = np.asarray(x, float)
    if a.size == 0:
        return float("nan")
    return float(np.percentile(a, q))


def bootstrap_ci(
    x: Sequence[float],
    stat=np.median,
    *,
    alpha: float = 0.05,
    n_boot: int = N_BOOT,
    seed: int = 0,
) -> tuple[float, float]:
    a = np.asarray(x, float)
    if a.size < 2:
        v = float(stat(a)) if a.size else float("nan")
        return v, v
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, a.size, size=(n_boot, a.size))
    stats = np.apply_along_axis(stat, 1, a[idx])
    return (
        float(np.percentile(stats, 100 * alpha / 2)),
        float(np.percentile(stats, 100 * (1 - alpha / 2))),
    )


# ---------------------------------------------------------------------------
# Hypothesis tests
# ---------------------------------------------------------------------------


def sign_flip_pvalue(d: np.ndarray, *, seed: int = 0) -> float:
    """Two-sided paired permutation (sign-flip) test on the mean of *d*.

    Exact for n <= 16 (all 2**n sign patterns), Monte Carlo above.
    """
    d = np.asarray(d, float)
    n = d.size
    if n == 0:
        return float("nan")
    obs = abs(d.mean())
    if obs == 0:
        return 1.0
    if n <= EXACT_PERM_MAX_N:
        m = 1 << n
        bits = (np.arange(m)[:, None] >> np.arange(n)) & 1
        signs = 1 - 2 * bits
        stats = np.abs((signs * d).mean(axis=1))
        return float((stats >= obs - 1e-15 * max(1.0, obs)).mean())
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(N_PERM, n))
    stats = np.abs((signs * d).mean(axis=1))
    # +1 smoothing: a Monte Carlo p-value is never exactly 0.
    return float(((stats >= obs - 1e-15 * max(1.0, obs)).sum() + 1) / (N_PERM + 1))


def min_p_paired(n: int) -> float:
    """Smallest attainable two-sided exact p-value with *n* pairs."""
    return 2.0 / (2**n) if n <= EXACT_PERM_MAX_N else 1.0 / (N_PERM + 1)


def mann_whitney_u(a: Sequence[float], b: Sequence[float]) -> tuple[float, float]:
    """Return ``(U_a, two-sided p)`` using the normal approximation with
    tie and continuity corrections."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    n1, n2 = a.size, b.size
    if n1 == 0 or n2 == 0:
        return float("nan"), float("nan")
    allv = np.concatenate([a, b])
    order = allv.argsort(kind="mergesort")
    ranks = np.empty(allv.size)
    sorted_v = allv[order]
    i = 0
    tie_term = 0.0
    while i < allv.size:
        j = i
        while j + 1 < allv.size and sorted_v[j + 1] == sorted_v[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2 + 1
        t = j - i + 1
        tie_term += t**3 - t
        i = j + 1
    r1 = ranks[:n1].sum()
    u1 = r1 - n1 * (n1 + 1) / 2
    mu = n1 * n2 / 2
    n = n1 + n2
    var = n1 * n2 / 12 * ((n + 1) - tie_term / (n * (n - 1))) if n > 1 else 0.0
    if var <= 0:
        return float(u1), 1.0
    z = (abs(u1 - mu) - 0.5) / math.sqrt(var)
    z = max(z, 0.0)
    p = math.erfc(z / math.sqrt(2))
    return float(u1), float(min(1.0, p))


def cliffs_delta(a: Sequence[float], b: Sequence[float]) -> float:
    """P(b > a) - P(b < a); in [-1, 1].  Positive means B tends higher."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    if a.size == 0 or b.size == 0:
        return float("nan")
    diff = b[:, None] - a[None, :]
    return float(((diff > 0).sum() - (diff < 0).sum()) / diff.size)


def holm(pvals: Sequence[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values (same order as input)."""
    p = np.asarray(pvals, float)
    m = p.size
    adj = np.full(m, np.nan)
    valid = ~np.isnan(p)
    idx = np.where(valid)[0]
    if idx.size == 0:
        return adj.tolist()
    order = idx[np.argsort(p[idx])]
    running = 0.0
    k = idx.size
    for rank, i in enumerate(order):
        val = (k - rank) * p[i]
        running = max(running, val)
        adj[i] = min(1.0, running)
    return adj.tolist()


# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------


@dataclass
class Comparison:
    mode: str  # "paired-ratio" | "paired-diff" | "unpaired"
    n_a: int
    n_b: int
    median_a: float
    median_b: float
    pct: float  # point estimate of relative change, B vs A (percent)
    ci_lo: float  # percent
    ci_hi: float  # percent
    p: float
    effect: float  # Cliff's delta (unpaired) or fraction of pairs where B>A
    cv_a: float
    cv_b: float

    def to_dict(self) -> dict:
        return asdict(self)


def _cv(x: np.ndarray) -> float:
    if x.size < 2 or x.mean() == 0:
        return float("nan")
    return float(x.std(ddof=1) / abs(x.mean()))


def paired_compare(
    a: Sequence[float], b: Sequence[float], *, alpha: float = 0.05, seed: int = 0
) -> Comparison:
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    assert a.size == b.size and a.size > 0
    n = a.size
    ratio_mode = bool((a > 0).all() and (b > 0).all())
    if ratio_mode:
        d = np.log(b / a)
        est = lambda x: math.expm1(float(x.mean()))  # noqa: E731
    else:
        # Zeros present (e.g. no cache hits): additive differences,
        # expressed relative to the mean of A.
        scale = float(a.mean())
        d = (b - a) / scale if scale else (b - a)
        est = lambda x: float(x.mean())  # noqa: E731
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(N_BOOT, n))
    boots = d[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    if ratio_mode:
        lo, hi = math.expm1(lo), math.expm1(hi)
    return Comparison(
        mode="paired-ratio" if ratio_mode else "paired-diff",
        n_a=n,
        n_b=n,
        median_a=float(np.median(a)),
        median_b=float(np.median(b)),
        pct=100 * est(d),
        ci_lo=100 * float(lo),
        ci_hi=100 * float(hi),
        p=sign_flip_pvalue(d, seed=seed),
        effect=float((b > a).mean() - (b < a).mean()),
        cv_a=_cv(a),
        cv_b=_cv(b),
    )


def unpaired_compare(
    a: Sequence[float], b: Sequence[float], *, alpha: float = 0.05, seed: int = 0
) -> Comparison:
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    rng = np.random.default_rng(seed)
    ia = rng.integers(0, a.size, size=(N_BOOT, a.size))
    ib = rng.integers(0, b.size, size=(N_BOOT, b.size))
    ma = np.median(a[ia], axis=1)
    mb = np.median(b[ib], axis=1)
    med_a, med_b = float(np.median(a)), float(np.median(b))
    if med_a > 0:
        with np.errstate(divide="ignore", invalid="ignore"):
            r = mb / ma
        r = r[np.isfinite(r)]
        lo, hi = np.percentile(r, [100 * alpha / 2, 100 * (1 - alpha / 2)])
        pct = 100 * (med_b / med_a - 1)
        lo, hi = 100 * (lo - 1), 100 * (hi - 1)
    else:
        pct, lo, hi = float("nan"), float("nan"), float("nan")
    _, p = mann_whitney_u(a, b)
    return Comparison(
        mode="unpaired",
        n_a=a.size,
        n_b=b.size,
        median_a=med_a,
        median_b=med_b,
        pct=float(pct),
        ci_lo=float(lo),
        ci_hi=float(hi),
        p=p,
        effect=cliffs_delta(a, b),
        cv_a=_cv(a),
        cv_b=_cv(b),
    )


# ---------------------------------------------------------------------------
# Verdict
# ---------------------------------------------------------------------------

IMPROVED = "improved"
REGRESSED = "regressed"
EQUIVALENT = "equivalent"
SLIGHT_BETTER = "slightly better"
SLIGHT_WORSE = "slightly worse"
INCONCLUSIVE = "inconclusive"


def verdict(
    c: Comparison,
    *,
    higher_is_better: bool,
    margin_pct: float,
    p_adj: float,
    alpha: float = 0.05,
) -> str:
    """Classify a comparison against a practical-significance margin.

    The change is oriented so positive means "better".  *improved* /
    *regressed* require the whole CI beyond the margin **and** a
    Holm-adjusted p below alpha.  *equivalent* requires the whole CI inside
    the margin (an equivalence test in the TOST spirit).
    """
    if c.n_a < 2 or c.n_b < 2 or any(
        math.isnan(v) for v in (c.pct, c.ci_lo, c.ci_hi)
    ):
        return INCONCLUSIVE
    sign = 1.0 if higher_is_better else -1.0
    lo, hi = sorted((sign * c.ci_lo, sign * c.ci_hi))
    sig = not math.isnan(p_adj) and p_adj < alpha
    m = margin_pct
    if lo > m and sig:
        return IMPROVED
    if hi < -m and sig:
        return REGRESSED
    if lo >= -m and hi <= m:
        return EQUIVALENT
    if lo > 0 and sig:
        return SLIGHT_BETTER
    if hi < 0 and sig:
        return SLIGHT_WORSE
    return INCONCLUSIVE


def reps_needed(cv: float, margin_pct: float, *, z: float = 1.96) -> float:
    """Rough number of paired reps for a CI half-width of *margin_pct*,
    given a per-rep coefficient of variation of the log ratio."""
    if math.isnan(cv) or margin_pct <= 0:
        return float("nan")
    return math.ceil((z * cv * 100 / margin_pct) ** 2)


def loglog_slope(x: Sequence[float], y: Sequence[float]) -> float:
    """OLS slope of log(y) on log(x): the scaling exponent."""
    lx, ly = np.log(np.asarray(x, float)), np.log(np.asarray(y, float))
    if lx.size < 2 or np.ptp(lx) == 0:
        return float("nan")
    return float(np.polyfit(lx, ly, 1)[0])
