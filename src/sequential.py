"""Always-valid (anytime-valid) inference for a two-variant A/B test.

Implements the mixture Sequential Probability Ratio Test (mSPRT) with a
zero-mean normal mixing distribution over the treatment effect, following the
"always-valid p-value" construction of Johari et al. (2017, 2022) and
Lindon & Malek (2022). The effect estimator is the difference in conversion
rates delta_hat = p_t - p_c with plug-in variance V; the mixture prior is
delta ~ N(0, tau^2).

The mixture likelihood ratio against H0: delta = 0 is

    Lambda_n = sqrt( V / (V + tau^2) )
               * exp( delta_hat^2 * tau^2 / (2 V (V + tau^2)) ).

Under H0, 1/Lambda_n is a non-negative supermartingale with expectation <= 1, so
by Ville's inequality P(exists n : 1/Lambda_n <= alpha) <= alpha. The
anytime-valid p-value p_n = min(1, 1/Lambda_n) can therefore be monitored
continuously: you may stop and reject the first time it falls below alpha,
with type-I error controlled at any (even data-dependent) stopping time.

Inverting the test over the null value gives a confidence sequence -- an
interval for delta that covers the truth at all sample sizes simultaneously
with probability >= 1 - alpha.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


def default_tau2(baseline_rate: float, mde_rel: float) -> float:
    """Tune the mixture variance to the minimum detectable effect.

    Centering the mixture's spread on the MDE (on the absolute scale) makes the
    test best-powered against the smallest effect the owner cares about, which
    is the standard practical choice."""
    mde_abs = abs(baseline_rate * mde_rel)
    return max(mde_abs, 1e-6) ** 2


def msprt_lambda(delta_hat, var, tau2, delta0=0.0):
    """Mixture likelihood ratio Lambda_n against H0: delta = delta0."""
    d = delta_hat - delta0
    return np.sqrt(var / (var + tau2)) * np.exp(d * d * tau2 / (2 * var * (var + tau2)))


def always_valid_pvalue(delta_hat, var, tau2, delta0=0.0):
    """Anytime-valid p-value p_n = min(1, 1/Lambda_n)."""
    return np.minimum(1.0, 1.0 / msprt_lambda(delta_hat, var, tau2, delta0))


def confidence_sequence(delta_hat, var, tau2, alpha=0.05):
    """(1 - alpha) confidence sequence for delta = p_t - p_c.

    Returns (lower, upper). Wider than a fixed-horizon CI by exactly the amount
    needed to stay valid under continuous monitoring."""
    radius = np.sqrt((2 * var * (var + tau2) / tau2)
                     * (np.log(1.0 / alpha) + 0.5 * np.log((var + tau2) / var)))
    return delta_hat - radius, delta_hat + radius


@dataclass
class SequentialResult:
    crossed: bool                 # has the anytime-valid p-value ever hit alpha?
    crossed_at_n: int | None      # total sample size at first crossing
    direction: str | None         # 'positive' / 'negative' at crossing
    final_av_pvalue: float        # running-min anytime-valid p-value
    final_cs: tuple[float, float] # confidence sequence on absolute lift
    trajectory: pd.DataFrame      # downsampled path for plotting


def sequential_trajectory(df, tau2, alpha=0.05, variant_col="variant",
                          conv_col="conversion", control_label="control",
                          treatment_label="treatment", min_per_arm=30,
                          max_points=400) -> SequentialResult:
    """Walk the experiment in arrival (row) order and evaluate the mSPRT at every
    step, returning whether/when a valid stopping boundary was crossed.

    Arrival order is taken as the row order of the CSV (assumed chronological).
    """
    is_t = (df[variant_col].to_numpy() == treatment_label)
    is_c = (df[variant_col].to_numpy() == control_label)
    conv = df[conv_col].to_numpy().astype(float)

    n_t = np.cumsum(is_t)
    n_c = np.cumsum(is_c)
    x_t = np.cumsum(conv * is_t)
    x_c = np.cumsum(conv * is_c)

    valid = (n_t >= min_per_arm) & (n_c >= min_per_arm)
    idx = np.where(valid)[0]
    if idx.size == 0:
        return SequentialResult(False, None, None, 1.0, (np.nan, np.nan),
                                pd.DataFrame())

    nt, nc = n_t[idx], n_c[idx]
    xt, xc = x_t[idx], x_c[idx]
    p_t, p_c = xt / nt, xc / nc
    delta = p_t - p_c
    var = p_c * (1 - p_c) / nc + p_t * (1 - p_t) / nt
    var = np.where(var <= 0, np.nan, var)

    av_p = always_valid_pvalue(delta, var, tau2)
    run_min = np.minimum.accumulate(np.nan_to_num(av_p, nan=1.0))
    cs_lo, cs_hi = confidence_sequence(delta, var, tau2, alpha)

    crossed_mask = run_min <= alpha
    if crossed_mask.any():
        first = int(np.argmax(crossed_mask))
        crossed = True
        crossed_at_n = int(nt[first] + nc[first])
        direction = "positive" if delta[first] > 0 else "negative"
    else:
        crossed, crossed_at_n, direction = False, None, None

    total_n = nt + nc
    traj = pd.DataFrame({
        "n_total": total_n, "n_control": nc, "n_treatment": nt,
        "abs_lift": delta, "av_pvalue": run_min, "cs_low": cs_lo, "cs_high": cs_hi,
    })
    if len(traj) > max_points:
        step = int(np.ceil(len(traj) / max_points))
        traj = traj.iloc[::step].reset_index(drop=True)

    return SequentialResult(
        crossed=crossed, crossed_at_n=crossed_at_n, direction=direction,
        final_av_pvalue=float(run_min[-1]),
        final_cs=(float(cs_lo[-1]), float(cs_hi[-1])), trajectory=traj)
