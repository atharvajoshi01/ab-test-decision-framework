"""Turn statistical output into a ship / no-ship / keep-running recommendation.

The verdict is intentionally transparent: every criterion is reported with its
pass/fail state and the thresholds used, so the recommendation can be audited
rather than trusted blindly.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from ab_stats import TestResult, power_to_detect_mde
from sequential import SequentialResult


@dataclass
class Decision:
    verdict: str                       # "Ship" | "Do Not Ship" | "Keep Running"
    color: str                         # for the UI badge
    headline: str
    criteria: list[dict] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)


def _crit(name, passed, detail):
    return {"name": name, "passed": bool(passed), "detail": detail}


def decide(fixed: TestResult, seq: SequentialResult, mde_rel: float,
           alpha: float = 0.05, target_power: float = 0.80) -> Decision:
    significant = fixed.p_value < alpha
    positive = fixed.abs_lift > 0
    meets_mde = fixed.rel_lift >= mde_rel
    # Power to detect the MDE at the achieved n -> basis for an informative null.
    power_mde = power_to_detect_mde(fixed.control.rate, mde_rel,
                                    fixed.control.n, fixed.treatment.n, alpha)
    well_powered = power_mde >= target_power
    seq_pos = seq.crossed and seq.direction == "positive"
    seq_neg = seq.crossed and seq.direction == "negative"

    criteria = [
        _crit(f"Fixed-horizon significant (p < {alpha})", significant,
              f"p = {fixed.p_value:.4f}"),
        _crit("Treatment direction positive", positive,
              f"absolute lift = {fixed.abs_lift*100:+.2f} pp"),
        _crit(f"Observed lift meets MDE (>= {mde_rel*100:.1f}%)", meets_mde,
              f"relative lift = {fixed.rel_lift*100:+.2f}%"),
        _crit("Always-valid boundary crossed", seq.crossed,
              (f"crossed at n = {seq.crossed_at_n:,} ({seq.direction})"
               if seq.crossed else
               f"anytime-valid p = {seq.final_av_pvalue:.4f} (not yet < {alpha})")),
        _crit(f"Powered to detect the MDE (>= {target_power:.0%})", well_powered,
              f"power for a {mde_rel*100:.1f}% lift at this n = {power_mde:.2f}"),
    ]

    # Harmful treatment -> stop, do not ship.
    if (significant and not positive) or seq_neg:
        return Decision(
            "Do Not Ship", "red",
            "Treatment is significantly worse than control.",
            criteria,
            ["The effect is negative and statistically resolved. Stop the test."])

    # Significant + practically meaningful -> ship.
    if (significant and positive and meets_mde) or (seq_pos and meets_mde):
        reasons = []
        if seq_pos:
            reasons.append(
                f"Always-valid boundary crossed at n = {seq.crossed_at_n:,}; "
                "you could have stopped early without inflating false positives.")
        if significant:
            reasons.append(f"Fixed-horizon p = {fixed.p_value:.4f} < {alpha}.")
        reasons.append(
            f"Observed lift {fixed.rel_lift*100:+.1f}% meets your "
            f"{mde_rel*100:.1f}% minimum.")
        return Decision("Ship", "green",
                        "Treatment wins on both significance and effect size.",
                        criteria, reasons)

    # Significant but below the effect size that matters -> not worth shipping.
    if significant and positive and not meets_mde:
        return Decision(
            "Do Not Ship", "orange",
            "Statistically significant, but the lift is below your minimum.",
            criteria,
            [f"Lift {fixed.rel_lift*100:+.1f}% is real but under the "
             f"{mde_rel*100:.1f}% threshold you set as worth shipping."])

    # Well-powered and still null -> accept the null.
    if well_powered and not significant:
        return Decision(
            "Do Not Ship", "orange",
            "Well-powered test with no detectable effect.",
            criteria,
            [f"Power is {fixed.power:.0%} at the observed effect yet p = "
             f"{fixed.p_value:.3f}. Further data is unlikely to change the call."])

    # Otherwise inconclusive.
    return Decision(
        "Keep Running", "gray",
        "Not enough evidence yet to ship or stop.",
        criteria,
        ["Neither the fixed-horizon test nor the always-valid boundary has "
         "resolved, and the test is underpowered at the current effect size."])
