"""Correctness tests: cross-check the frequentist stats against statsmodels and
verify the mSPRT actually controls type-I error under continuous monitoring."""
import numpy as np
import pandas as pd
import pytest
from statsmodels.stats.proportion import (proportions_ztest,
                                          samplesize_proportions_2indep_onetail)

from ab_stats import (two_proportion_test, required_sample_size,
                      achieved_power, power_to_detect_mde, summarize_counts)
from sequential import (sequential_trajectory, default_tau2,
                        confidence_sequence, always_valid_pvalue)
from decision import decide


def test_pvalue_matches_statsmodels():
    n_c, x_c, n_t, x_t = 8000, 800, 8000, 1040
    r = two_proportion_test(n_c, x_c, n_t, x_t)
    z_sm, p_sm = proportions_ztest([x_t, x_c], [n_t, n_c])  # pooled by default
    assert r.p_value == pytest.approx(p_sm, rel=1e-6)
    assert abs(r.z_stat) == pytest.approx(abs(z_sm), rel=1e-6)


def test_lift_and_ci():
    r = two_proportion_test(8000, 800, 8000, 1040)
    assert r.abs_lift == pytest.approx(0.03, abs=1e-9)
    assert r.rel_lift == pytest.approx(0.30, abs=1e-9)
    lo, hi = r.ci_abs
    assert lo < r.abs_lift < hi          # point estimate inside its CI
    assert lo > 0                        # decisive winner excludes zero


def test_sample_size_matches_statsmodels():
    p_c, mde_rel = 0.10, 0.10
    n = required_sample_size(p_c, mde_rel, alpha=0.05, power=0.80)
    p_t = p_c * (1 + mde_rel)
    n_sm = samplesize_proportions_2indep_onetail(
        diff=p_t - p_c, prop2=p_c, power=0.80, alpha=0.05, alternative="two-sided")
    assert n == pytest.approx(float(n_sm), rel=0.05)


def test_power_monotonic_in_n():
    p_c, p_t = 0.10, 0.12
    powers = [achieved_power(p_c, p_t, n, n) for n in (1000, 5000, 20000)]
    assert powers[0] < powers[1] < powers[2]
    assert powers[-1] > 0.9


def test_confidence_sequence_wider_than_fixed():
    r = two_proportion_test(5000, 500, 5000, 560)
    tau2 = default_tau2(0.10, 0.05)
    var = (r.control.rate * (1 - r.control.rate) / r.control.n
           + r.treatment.rate * (1 - r.treatment.rate) / r.treatment.n)
    lo, hi = confidence_sequence(r.abs_lift, var, tau2, alpha=0.05)
    assert (hi - lo) > (r.ci_abs[1] - r.ci_abs[0])  # always-valid pays a width premium


def test_msprt_type_one_error_controlled():
    """Under H0 (no effect), the fraction of null experiments that ever cross the
    always-valid boundary while peeking continuously must stay near alpha."""
    rng = np.random.default_rng(0)
    alpha, n_per_arm, sims = 0.05, 1500, 200
    tau2 = default_tau2(0.10, 0.05)
    crossings = 0
    for _ in range(sims):
        conv = rng.binomial(1, 0.10, size=2 * n_per_arm)
        variant = np.array(["control", "treatment"] * n_per_arm)
        df = pd.DataFrame({"variant": variant, "conversion": conv})
        if sequential_trajectory(df, tau2, alpha=alpha, min_per_arm=30).crossed:
            crossings += 1
    emp = crossings / sims
    assert emp <= 0.12  # Ville's bound is alpha; allow Monte-Carlo slack


@pytest.mark.parametrize("name,expected", [
    ("winner", "Ship"), ("null", "Do Not Ship"), ("borderline", "Keep Running")])
def test_example_verdicts(name, expected):
    df = pd.read_csv(f"examples/{name}.csv")
    n_c, x_c, n_t, x_t = summarize_counts(df)
    r = two_proportion_test(n_c, x_c, n_t, x_t)
    seq = sequential_trajectory(df, default_tau2(r.control.rate, 0.05))
    assert decide(r, seq, mde_rel=0.05).verdict == expected
