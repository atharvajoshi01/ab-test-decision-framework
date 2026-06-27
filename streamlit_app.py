"""A/B Test Decision Framework — Streamlit app.

Upload raw experiment results, get a ship / no-ship / keep-running decision backed
by a fixed-horizon test, an always-valid sequential test (mSPRT), and a power
analysis. Includes a pre-experiment sample-size planner.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from ab_stats import (two_proportion_test, required_sample_size,  # noqa: E402
                      power_to_detect_mde, summarize_counts)
from sequential import sequential_trajectory, default_tau2        # noqa: E402
from decision import decide                                       # noqa: E402

EXAMPLES = Path(__file__).resolve().parent / "examples"
st.set_page_config(page_title="A/B Test Decision Framework", page_icon="🧪",
                   layout="wide")


# ----------------------------------------------------------------------------- helpers
def verdict_banner(d):
    icon = {"Ship": "✅", "Do Not Ship": "🛑", "Keep Running": "⏳"}[d.verdict]
    box = {"green": st.success, "red": st.error,
           "orange": st.warning, "gray": st.info}[d.color]
    box(f"### {icon} {d.verdict}\n**{d.headline}**")
    for r in d.reasons:
        st.write("• " + r)
    with st.expander("Decision criteria (audit trail)"):
        for c in d.criteria:
            st.write(f"{'✅' if c['passed'] else '⬜️'} **{c['name']}** — {c['detail']}")


def sequential_chart(seq, alpha):
    t = seq.trajectory
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=t.n_total, y=t.cs_high * 100, mode="lines",
                             line=dict(width=0), showlegend=False,
                             hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=t.n_total, y=t.cs_low * 100, mode="lines",
                             fill="tonexty", fillcolor="rgba(22,160,133,0.18)",
                             line=dict(width=0), name="95% confidence sequence"))
    fig.add_trace(go.Scatter(x=t.n_total, y=t.abs_lift * 100, mode="lines",
                             line=dict(color="#2c3e50", width=2.5),
                             name="Observed absolute lift"))
    fig.add_hline(y=0, line=dict(color="#c0392b", dash="dash"))
    if seq.crossed:
        fig.add_vline(x=seq.crossed_at_n, line=dict(color="#27ae60", dash="dot"),
                      annotation_text=f"boundary crossed (n={seq.crossed_at_n:,})")
    fig.update_layout(template="plotly_white", height=380,
                      xaxis_title="Cumulative sample size",
                      yaxis_title="Absolute lift (percentage points)",
                      legend=dict(orientation="h", y=1.12))
    return fig


# ----------------------------------------------------------------------------- sidebar
st.sidebar.header("Settings")
alpha = st.sidebar.slider("Significance level (alpha)", 0.01, 0.10, 0.05, 0.01)
mde_rel = st.sidebar.number_input(
    "Minimum detectable effect (relative lift you care about)",
    0.005, 1.0, 0.05, 0.005, format="%.3f",
    help="The smallest relative improvement worth shipping, e.g. 0.05 = +5%.")
target_power = st.sidebar.slider("Target power", 0.50, 0.99, 0.80, 0.05)
st.sidebar.caption("Control / treatment labels are read from the `variant` column.")

st.title("🧪 A/B Test Decision Framework")
st.caption("From raw experiment results to a defensible ship / no-ship decision — "
           "fixed-horizon test, always-valid sequential test, and power analysis.")

tab_analyze, tab_plan = st.tabs(["📊 Analyze results", "🧮 Plan an experiment"])

# ============================================================================= ANALYZE
with tab_analyze:
    st.subheader("1. Load experiment results")
    c1, c2 = st.columns([2, 1])
    up = c1.file_uploader("Upload a CSV (columns: variant, user_id, conversion, "
                          "revenue [optional])", type="csv")
    # A ?example=winner|null|borderline query param preloads a dataset, so the
    # demo (and shareable links) land directly on a result.
    opts = ["—", "winner", "null", "borderline"]
    qp = st.query_params.get("example")
    ex = c2.selectbox("…or try an example", opts,
                      index=opts.index(qp) if qp in opts else 0)

    df = None
    if up is not None:
        df = pd.read_csv(up)
    elif ex != "—":
        df = pd.read_csv(EXAMPLES / f"{ex}.csv")

    if df is None:
        st.info("Upload a CSV or pick an example to begin. Expected columns: "
                "`variant` (control/treatment), `user_id`, `conversion` (0/1), "
                "and optionally `revenue`.")
    else:
        missing = {"variant", "conversion"} - set(df.columns)
        if missing:
            st.error(f"CSV is missing required column(s): {', '.join(missing)}")
            st.stop()
        try:
            n_c, x_c, n_t, x_t = summarize_counts(df)
        except ValueError as e:
            st.error(str(e))
            st.stop()

        res = two_proportion_test(n_c, x_c, n_t, x_t, alpha=alpha)
        tau2 = default_tau2(res.control.rate, mde_rel)
        seq = sequential_trajectory(df, tau2, alpha=alpha)
        d = decide(res, seq, mde_rel=mde_rel, alpha=alpha, target_power=target_power)

        st.subheader("2. Decision")
        verdict_banner(d)

        st.subheader("3. Headline statistics")
        m = st.columns(4)
        m[0].metric("Control", f"{res.control.rate:.2%}",
                    f"{res.control.conversions:,}/{res.control.n:,}")
        m[1].metric("Treatment", f"{res.treatment.rate:.2%}",
                    f"{res.treatment.conversions:,}/{res.treatment.n:,}")
        m[2].metric("Relative lift", f"{res.rel_lift:+.1%}",
                    f"abs {res.abs_lift*100:+.2f} pp")
        m[3].metric("p-value", f"{res.p_value:.4f}",
                    "significant" if res.p_value < alpha else "not significant",
                    delta_color="off")
        m2 = st.columns(4)
        m2[0].metric("95% CI on absolute lift",
                     f"[{res.ci_abs[0]*100:+.2f}, {res.ci_abs[1]*100:+.2f}] pp")
        m2[1].metric("95% CI on relative lift",
                     f"[{res.ci_rel[0]*100:+.1f}, {res.ci_rel[1]*100:+.1f}] %")
        m2[2].metric("Power at observed effect", f"{res.power:.0%}")
        m2[3].metric(f"Power to detect {mde_rel:.0%} MDE",
                     f"{power_to_detect_mde(res.control.rate, mde_rel, n_c, n_t, alpha):.0%}")

        st.subheader("4. Always-valid sequential test (mSPRT)")
        sc1, sc2 = st.columns([3, 1])
        if seq.trajectory.empty:
            sc1.info("Need at least 30 users per arm before sequential monitoring.")
        else:
            sc1.plotly_chart(sequential_chart(seq, alpha), use_container_width=True)
        sc2.metric("Anytime-valid p-value", f"{seq.final_av_pvalue:.4f}")
        if seq.crossed:
            sc2.success(f"Boundary crossed at n = {seq.crossed_at_n:,} "
                        f"({seq.direction}). You could have stopped here.")
        else:
            sc2.info("Boundary not crossed — continuous monitoring has not "
                     "reached significance.")
        sc2.caption("The confidence sequence is valid at every sample size at "
                    "once, so peeking does not inflate the false-positive rate.")

        if "revenue" in df.columns:
            st.subheader("5. Revenue per user (secondary metric)")
            rc = df[df.variant == "control"]["revenue"].to_numpy()
            rt = df[df.variant == "treatment"]["revenue"].to_numpy()
            tstat, prev = stats.ttest_ind(rt, rc, equal_var=False)
            rcols = st.columns(3)
            rcols[0].metric("Control ARPU", f"${rc.mean():.2f}")
            rcols[1].metric("Treatment ARPU", f"${rt.mean():.2f}",
                            f"{(rt.mean()/rc.mean()-1)*100:+.1f}%")
            rcols[2].metric("Welch t-test p-value", f"{prev:.4f}")

# ============================================================================= PLAN
with tab_plan:
    st.subheader("Pre-experiment sample-size planner")
    st.caption("How many users per variant do you need before you start?")
    p1, p2 = st.columns(2)
    base = p1.number_input("Baseline conversion rate", 0.001, 0.999, 0.10, 0.005,
                           format="%.3f")
    mde_plan = p1.number_input("Minimum detectable effect (relative)", 0.005, 1.0,
                               0.05, 0.005, format="%.3f")
    alpha_plan = p2.number_input("Significance level (alpha)", 0.01, 0.10, 0.05, 0.01)
    power_plan = p2.number_input("Power", 0.50, 0.99, 0.80, 0.05)

    try:
        n = required_sample_size(base, mde_plan, alpha_plan, power_plan)
        st.markdown(f"### Required sample size: **{n:,} per variant** "
                    f"({2*n:,} total)")
        st.caption(f"To detect a {mde_plan:.1%} relative lift on a {base:.1%} "
                   f"baseline at alpha={alpha_plan}, power={power_plan:.0%}.")

        mdes = np.linspace(max(0.01, mde_plan / 4), mde_plan * 3, 40)
        ns = [required_sample_size(base, m, alpha_plan, power_plan) for m in mdes]
        fig = go.Figure(go.Scatter(x=mdes * 100, y=ns, mode="lines",
                                   line=dict(color="#2c3e50", width=3)))
        fig.add_vline(x=mde_plan * 100, line=dict(color="#27ae60", dash="dot"),
                      annotation_text="your MDE")
        fig.update_layout(template="plotly_white", height=380,
                          xaxis_title="Minimum detectable effect (relative %)",
                          yaxis_title="Sample size per variant",
                          title="Smaller effects cost dramatically more data")
        st.plotly_chart(fig, use_container_width=True)
    except ValueError as e:
        st.error(str(e))

st.divider()
st.caption("Methodology: two-proportion z-test (pooled for testing, unpooled for "
           "the interval); mSPRT with a zero-mean normal mixture (Johari et al.; "
           "Lindon & Malek 2022) for always-valid inference. Built with Streamlit, "
           "scipy, statsmodels, plotly.")
