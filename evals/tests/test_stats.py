import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from hopeval import stats, policy  # noqa: E402
from hopeval.sim import PrefixCache  # noqa: E402


def test_exact_sign_flip_known_value():
    # all-positive differences, n=5: only the two extreme sign patterns are as extreme
    assert math.isclose(stats.sign_flip_pvalue(np.array([1.0] * 5)), 2 / 32)


def test_sign_flip_symmetric_is_insignificant():
    assert stats.sign_flip_pvalue(np.array([1, -1, 2, -2, 0.5, -0.5])) > 0.9


def test_mann_whitney_matches_known():
    # classic example: U for a=[1,2,3], b=[4,5,6] is 0
    u, p = stats.mann_whitney_u([1, 2, 3], [4, 5, 6])
    assert u == 0 and p < 0.15
    _, p_same = stats.mann_whitney_u([1, 2, 3, 4], [1, 2, 3, 4])
    assert p_same > 0.9


def test_holm_monotone_and_bounded():
    adj = stats.holm([0.01, 0.04, 0.03])
    assert adj[0] == 0.03 and adj[2] == 0.06 and adj[1] == 0.06


def test_paired_compare_recovers_known_ratio():
    rng = np.random.default_rng(0)
    a = 100 * rng.lognormal(0, 0.05, 30)
    b = a * 0.8 * rng.lognormal(0, 0.02, 30)
    c = stats.paired_compare(a, b)
    assert -22 < c.pct < -18 and c.ci_hi < -15 and c.p < 0.001


def test_false_positive_rate_under_null():
    rng = np.random.default_rng(1)
    hits = 0
    for i in range(300):
        a = rng.lognormal(0, 0.1, 10)
        b = rng.lognormal(0, 0.1, 10)
        hits += stats.paired_compare(a, b, seed=i).p < 0.05
    assert hits / 300 < 0.09  # nominal 0.05


def test_verdicts():
    mk = lambda pct, lo, hi: stats.Comparison("x", 10, 10, 1, 1, pct, lo, hi, 0.001, 0, 0, 0)  # noqa: E731
    v = lambda c, hib=True: stats.verdict(c, higher_is_better=hib, margin_pct=5, p_adj=0.001)  # noqa: E731
    assert v(mk(20, 15, 25)) == stats.IMPROVED
    assert v(mk(-20, -25, -15)) == stats.REGRESSED
    assert v(mk(-20, -25, -15), hib=False) == stats.IMPROVED  # lower is better
    assert v(mk(1, -2, 3)) == stats.EQUIVALENT
    assert v(mk(3, 1, 4.5)) == stats.EQUIVALENT
    assert v(mk(4, 1, 7)) == stats.SLIGHT_BETTER
    assert v(mk(5, -10, 20)) == stats.INCONCLUSIVE


def test_policy_is_deterministic_and_correct():
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "LOOKUP key=abc"}]
    c, calls, key, step = policy.decide(msgs, 2)
    assert calls[0]["args"] == {"key": "abc"} and calls[1]["args"] == {"key": "abc.1"} and key == "abc"
    msgs += [{"role": "assistant", "content": "", "tool_calls": calls},
             {"role": "tool", "content": f"VALUE:{policy.value_for('abc')}"},
             {"role": "tool", "content": "ERROR: x"}]
    c, calls, *_ = policy.decide(msgs, 2)
    assert c == policy.expected_answer("abc", 2, {"abc.1"}) and not calls


def test_prefix_cache_only_hits_stable_prefix():
    pc = PrefixCache()
    base = [f"w{i}" for i in range(64)]
    assert pc.lookup_and_insert(base) == 0
    assert pc.lookup_and_insert(base + ["x"] * 16) == 64  # prefix reused
    assert pc.lookup_and_insert(["new"] + base[1:]) == 0  # prefix broken at token 0 -> no hit
