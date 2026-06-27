"""Fixed-horizon frequentist statistics for a two-variant A/B test.

Pure functions (no Streamlit) so they are unit-testable and reusable. Conversion
rates are means of Bernoulli outcomes, so a two-proportion z-test applies.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
from scipy import stats


@dataclass
class GroupStats:
    n: int
    conversions: int
    rate: float


@dataclass
class TestResult:
    control: GroupStats
    treatment: GroupStats
    abs_lift: float            # p_t - p_c
    rel_lift: float            # (p_t - p_c) / p_c
    p_value: float            # two-sided two-proportion z-test (pooled)
    z_stat: float
    ci_abs: tuple[float, float]   # 95% CI on absolute lift (unpooled)
    ci_rel: tuple[float, float]   # 95% CI on relative lift
    power: float              # achieved power at the observed effect size

    def to_dict(self) -> dict:
        d = asdict(self)
        return d


def _group(n: int, conversions: int) -> GroupStats:
    rate = conversions / n if n else float("nan")
    return GroupStats(n=int(n), conversions=int(conversions), rate=rate)


def two_proportion_test(n_c: int, x_c: int, n_t: int, x_t: int,
                        alpha: float = 0.05) -> TestResult:
    """Two-sided two-proportion z-test with lift, CIs and achieved power.

    n_c/n_t are sample sizes, x_c/x_t are conversion counts. The hypothesis test
    uses the pooled-variance z-statistic (standard for H0: p_t = p_c); the CI on
    the difference uses the unpooled variance (standard for interval estimation).
    """
    if min(n_c, n_t) <= 0:
        raise ValueError("Both variants need at least one observation.")
    p_c, p_t = x_c / n_c, x_t / n_t
    abs_lift = p_t - p_c
    rel_lift = abs_lift / p_c if p_c > 0 else float("nan")

    # Pooled z-test for the hypothesis test.
    p_pool = (x_c + x_t) / (n_c + n_t)
    se_pool = np.sqrt(p_pool * (1 - p_pool) * (1 / n_c + 1 / n_t))
    z = abs_lift / se_pool if se_pool > 0 else 0.0
    p_value = 2 * stats.norm.sf(abs(z))

    # Unpooled SE for the confidence interval on the difference.
    se_unpooled = np.sqrt(p_c * (1 - p_c) / n_c + p_t * (1 - p_t) / n_t)
    zc = stats.norm.ppf(1 - alpha / 2)
    ci_abs = (abs_lift - zc * se_unpooled, abs_lift + zc * se_unpooled)
    ci_rel = ((ci_abs[0] / p_c, ci_abs[1] / p_c) if p_c > 0
              else (float("nan"), float("nan")))

    power = achieved_power(p_c, p_t, n_c, n_t, alpha)
    return TestResult(
        control=_group(n_c, x_c), treatment=_group(n_t, x_t),
        abs_lift=abs_lift, rel_lift=rel_lift, p_value=p_value, z_stat=z,
        ci_abs=ci_abs, ci_rel=ci_rel, power=power)


def achieved_power(p_c: float, p_t: float, n_c: int, n_t: int,
                   alpha: float = 0.05) -> float:
    """Power of the two-sided two-proportion z-test at the *observed* effect.

    Post-hoc "observed power" is a descriptive quantity (it is a deterministic
    function of the p-value); reported for context, not as evidence on its own.
    """
    if p_c == p_t:
        return alpha
    se_unpooled = np.sqrt(p_c * (1 - p_c) / n_c + p_t * (1 - p_t) / n_t)
    if se_unpooled == 0:
        return 1.0
    zc = stats.norm.ppf(1 - alpha / 2)
    ncp = abs(p_t - p_c) / se_unpooled
    return float(stats.norm.sf(zc - ncp) + stats.norm.cdf(-zc - ncp))


def power_to_detect_mde(p_c: float, mde_rel: float, n_c: int, n_t: int,
                        alpha: float = 0.05) -> float:
    """Power to detect an effect of size MDE (relative) at the achieved sample
    size. This is the right quantity for declaring an *informative null*: if the
    test was well-powered for the MDE and still found nothing, the null is
    credible (unlike post-hoc power at the observed effect)."""
    p_t = p_c * (1 + mde_rel)
    if not 0 < p_t < 1:
        return float("nan")
    return achieved_power(p_c, p_t, n_c, n_t, alpha)


def required_sample_size(baseline_rate: float, mde_rel: float,
                         alpha: float = 0.05, power: float = 0.80,
                         two_sided: bool = True) -> int:
    """Required sample size PER VARIANT for a two-proportion test.

    baseline_rate: control conversion rate p_c.
    mde_rel: minimum detectable effect as a relative lift (e.g. 0.05 = +5%).
    Returns n per arm (equal allocation).
    """
    if not 0 < baseline_rate < 1:
        raise ValueError("baseline_rate must be in (0, 1).")
    p_c = baseline_rate
    p_t = p_c * (1 + mde_rel)
    if not 0 < p_t < 1:
        raise ValueError("Implied treatment rate is outside (0, 1).")
    z_alpha = stats.norm.ppf(1 - alpha / (2 if two_sided else 1))
    z_beta = stats.norm.ppf(power)
    pbar = (p_c + p_t) / 2
    # Standard formula with pooled term under H0 and per-arm term under H1.
    num = (z_alpha * np.sqrt(2 * pbar * (1 - pbar))
           + z_beta * np.sqrt(p_c * (1 - p_c) + p_t * (1 - p_t))) ** 2
    n = num / (p_t - p_c) ** 2
    return int(np.ceil(n))


def summarize_counts(df, variant_col="variant", conv_col="conversion",
                     control_label="control", treatment_label="treatment"):
    """Collapse a long per-user dataframe into (n_c, x_c, n_t, x_t)."""
    g = df.groupby(variant_col)[conv_col].agg(["count", "sum"])
    if control_label not in g.index or treatment_label not in g.index:
        raise ValueError(
            f"`{variant_col}` must contain '{control_label}' and "
            f"'{treatment_label}'. Found: {list(g.index)}")
    n_c, x_c = int(g.loc[control_label, "count"]), int(g.loc[control_label, "sum"])
    n_t, x_t = int(g.loc[treatment_label, "count"]), int(g.loc[treatment_label, "sum"])
    return n_c, x_c, n_t, x_t
