"""A/B Test Decision Framework — executive decision dashboard.

Opens pre-loaded on a demo experiment so a visitor sees an insightful, populated
view immediately: a ship/no-ship verdict, KPI cards, and charts. Uploading your
own CSV is a side action. All statistics live in src/ (fixed-horizon two-
proportion test + always-valid mSPRT sequential test).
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
from ab_stats import (two_proportion_test, required_sample_size,   # noqa: E402
                      power_to_detect_mde, summarize_counts)
from sequential import sequential_trajectory, default_tau2         # noqa: E402
from decision import decide                                        # noqa: E402

ROOT = Path(__file__).resolve().parent
EXAMPLES = ROOT / "examples"
st.set_page_config(page_title="A/B Test Decision Framework", page_icon="🧪",
                   layout="wide", initial_sidebar_state="collapsed")

PALETTE = {"green": "#16a085", "red": "#e74c3c", "orange": "#e67e22",
           "gray": "#7f8c8d", "ink": "#1f2d3d", "muted": "#8a97a6"}
SCENARIOS = {
    "Clear winner": ("winner", "A decisive, ship-it result."),
    "No effect": ("null", "A well-powered null — do not ship."),
    "Borderline": ("borderline", "Inconclusive — keep running."),
}

# --------------------------------------------------------------------------- styling
st.markdown("""
<style>
#MainMenu, header, footer {visibility: hidden;}
.block-container {padding-top: 1.6rem; padding-bottom: 2rem; max-width: 1180px;}
.hero-title {font-size: 2.1rem; font-weight: 800; color: #1f2d3d; margin-bottom:.1rem;}
.hero-sub {color: #8a97a6; font-size: 1.02rem; margin-bottom: 1.1rem;}
.verdict {display:flex; align-items:center; gap:1.1rem; border-radius:16px;
  padding:1.3rem 1.6rem; margin:.2rem 0 1.3rem 0;
  box-shadow:0 6px 22px rgba(31,45,61,.08);}
.verdict .icon {font-size:2.7rem; line-height:1;}
.verdict .vtitle {font-size:1.7rem; font-weight:800; line-height:1.1;}
.verdict .vsub {color:#5b6b7b; font-size:1.0rem; margin-top:.15rem;}
.verdict .vbig {margin-left:auto; text-align:right;}
.verdict .vbig .n {font-size:2.0rem; font-weight:800;}
.verdict .vbig .l {font-size:.8rem; color:#8a97a6; text-transform:uppercase; letter-spacing:.04em;}
.kpi {background:#fff; border:1px solid #eef1f4; border-radius:14px; padding:1.0rem 1.1rem;
  box-shadow:0 2px 10px rgba(31,45,61,.04); height:100%;}
.kpi .label {font-size:.72rem; color:#8a97a6; text-transform:uppercase; letter-spacing:.05em; font-weight:700;}
.kpi .value {font-size:1.7rem; font-weight:800; color:#1f2d3d; line-height:1.2; margin-top:.15rem;}
.kpi .sub {font-size:.82rem; color:#8a97a6; margin-top:.1rem;}
.section {font-size:1.15rem; font-weight:800; color:#1f2d3d; margin:1.4rem 0 .5rem 0;}
.badge {display:inline-block; padding:.12rem .5rem; border-radius:999px; font-size:.74rem; font-weight:700;}
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------------------------------- helpers
@st.cache_data(show_spinner=False)
def load_example(slug: str) -> pd.DataFrame:
    return pd.read_csv(EXAMPLES / f"{slug}.csv")


@st.cache_data(show_spinner=False)
def analyze(df: pd.DataFrame, alpha: float, mde_rel: float, target_power: float):
    n_c, x_c, n_t, x_t = summarize_counts(df)
    res = two_proportion_test(n_c, x_c, n_t, x_t, alpha=alpha)
    seq = sequential_trajectory(df, default_tau2(res.control.rate, mde_rel), alpha=alpha)
    dec = decide(res, seq, mde_rel=mde_rel, alpha=alpha, target_power=target_power)
    pwr_mde = power_to_detect_mde(res.control.rate, mde_rel, n_c, n_t, alpha)
    return res, seq, dec, pwr_mde


def kpi(label, value, sub=""):
    st.markdown(f"<div class='kpi'><div class='label'>{label}</div>"
                f"<div class='value'>{value}</div><div class='sub'>{sub}</div></div>",
                unsafe_allow_html=True)


def verdict_hero(dec, res):
    c = PALETTE[dec.color]
    tint = {"green": "#eafaf5", "red": "#fdecea", "orange": "#fdf2e6",
            "gray": "#f2f4f6"}[dec.color]
    icon = {"Ship": "✅", "Do Not Ship": "🛑", "Keep Running": "⏳"}[dec.verdict]
    st.markdown(
        f"<div class='verdict' style='background:{tint}; border-left:7px solid {c};'>"
        f"<div class='icon'>{icon}</div>"
        f"<div><div class='vtitle' style='color:{c}'>{dec.verdict}</div>"
        f"<div class='vsub'>{dec.headline}</div></div>"
        f"<div class='vbig'><div class='n' style='color:{c}'>{res.rel_lift*100:+.1f}%</div>"
        f"<div class='l'>relative lift</div></div></div>", unsafe_allow_html=True)


def rate_chart(res, alpha):
    zc = stats.norm.ppf(1 - alpha / 2)
    labels, rates, errs, colors = [], [], [], []
    for g, col in [(res.control, "#95a5a6"), (res.treatment, PALETTE["green"])]:
        se = np.sqrt(g.rate * (1 - g.rate) / g.n)
        labels.append("Control" if col == "#95a5a6" else "Treatment")
        rates.append(g.rate * 100); errs.append(zc * se * 100); colors.append(col)
    fig = go.Figure(go.Bar(
        x=labels, y=rates, marker_color=colors,
        error_y=dict(type="data", array=errs, color="#5b6b7b", thickness=1.5),
        text=[f"{r:.2f}%" for r in rates], textposition="outside"))
    fig.update_layout(template="plotly_white", height=320, margin=dict(t=14, b=10),
                      yaxis_title="Conversion rate (%)", showlegend=False)
    return fig


def sequence_chart(seq):
    t = seq.trajectory
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=t.n_total, y=t.cs_high * 100, mode="lines",
                             line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=t.n_total, y=t.cs_low * 100, mode="lines", fill="tonexty",
                             fillcolor="rgba(22,160,133,0.16)", line=dict(width=0),
                             name="95% confidence sequence"))
    fig.add_trace(go.Scatter(x=t.n_total, y=t.abs_lift * 100, mode="lines",
                             line=dict(color=PALETTE["ink"], width=2.5),
                             name="Observed lift"))
    fig.add_hline(y=0, line=dict(color=PALETTE["red"], dash="dash"))
    if seq.crossed:
        fig.add_vline(x=seq.crossed_at_n, line=dict(color=PALETTE["green"], dash="dot"),
                      annotation_text=f"stop @ {seq.crossed_at_n:,}")
    fig.update_layout(template="plotly_white", height=320, margin=dict(t=14, b=10),
                      yaxis_title="Absolute lift (pp)", xaxis_title="Cumulative sample size",
                      legend=dict(orientation="h", y=1.16, x=0))
    return fig


# --------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("### Decision settings")
    alpha = st.slider("Significance level (alpha)", 0.01, 0.10, 0.05, 0.01)
    mde_rel = st.number_input("Minimum detectable effect (relative)", 0.005, 1.0,
                              0.05, 0.005, format="%.3f",
                              help="Smallest relative lift worth shipping, e.g. 0.05 = +5%.")
    target_power = st.slider("Target power", 0.50, 0.99, 0.80, 0.05)
    st.caption("Variant labels are read from the `variant` column "
               "(control / treatment).")

# --------------------------------------------------------------------------- header
st.markdown("<div class='hero-title'>🧪 A/B Test Decision Framework</div>",
            unsafe_allow_html=True)
st.markdown("<div class='hero-sub'>Turn raw experiment results into a defensible "
            "ship / no-ship call — with always-valid stats that make peeking safe.</div>",
            unsafe_allow_html=True)

tab_dash, tab_plan = st.tabs(["📊 Decision dashboard", "🧮 Plan an experiment"])

# ============================================================================ DASHBOARD
with tab_dash:
    qp = st.query_params.get("example")
    default_label = next((k for k, v in SCENARIOS.items() if v[0] == qp), "Clear winner")

    top = st.columns([3, 2])
    choice = top[0].segmented_control(
        "Demo scenario", list(SCENARIOS), default=default_label,
        help="Three built-in experiments. Or upload your own on the right.")
    up = top[1].file_uploader("📤 Analyze your own CSV "
                              "(variant, user_id, conversion, revenue)", type="csv")

    if up is not None:
        df, source = pd.read_csv(up), "your upload"
    else:
        slug = SCENARIOS[choice or "Clear winner"][0]
        df, source = load_example(slug), f"demo: {choice or 'Clear winner'}"

    missing = {"variant", "conversion"} - set(df.columns)
    if missing:
        st.error(f"CSV is missing required column(s): {', '.join(missing)}")
        st.stop()
    try:
        res, seq, dec, pwr_mde = analyze(df, alpha, mde_rel, target_power)
    except ValueError as e:
        st.error(str(e))
        st.stop()

    st.caption(f"Showing **{source}** · {res.control.n + res.treatment.n:,} users")
    verdict_hero(dec, res)

    # KPI row
    k = st.columns(5)
    with k[0]:
        kpi("Control", f"{res.control.rate:.2%}", f"{res.control.conversions:,}/{res.control.n:,}")
    with k[1]:
        kpi("Treatment", f"{res.treatment.rate:.2%}",
            f"{res.treatment.conversions:,}/{res.treatment.n:,}")
    with k[2]:
        kpi("Absolute lift", f"{res.abs_lift*100:+.2f} pp",
            f"95% CI [{res.ci_abs[0]*100:+.2f}, {res.ci_abs[1]*100:+.2f}]")
    with k[3]:
        sig = "significant" if res.p_value < alpha else "not significant"
        kpi("p-value", f"{res.p_value:.4f}", sig)
    with k[4]:
        stop = f"stop @ {seq.crossed_at_n:,}" if seq.crossed else "boundary not crossed"
        kpi("Early stop?", "Yes" if seq.crossed else "No", stop)

    # Charts
    g = st.columns(2)
    g[0].markdown("**Conversion rate with 95% CI**")
    g[0].plotly_chart(rate_chart(res, alpha), use_container_width=True)
    g[1].markdown("**Always-valid confidence sequence** (lift over the experiment)")
    if seq.trajectory.empty:
        g[1].info("Need at least 30 users per arm for sequential monitoring.")
    else:
        g[1].plotly_chart(sequence_chart(seq), use_container_width=True)

    # Why this verdict
    st.markdown("<div class='section'>Why this verdict</div>", unsafe_allow_html=True)
    wc = st.columns([3, 2])
    with wc[0]:
        for r in dec.reasons:
            st.write("• " + r)
        with st.expander("Full decision criteria (audit trail)"):
            for c in dec.criteria:
                st.write(f"{'✅' if c['passed'] else '⬜️'} **{c['name']}** — {c['detail']}")
    with wc[1]:
        kpi("Power to detect your MDE", f"{pwr_mde:.0%}",
            f"for a {mde_rel*100:.1f}% lift at this sample size")
        st.write("")
        kpi("Anytime-valid p-value", f"{seq.final_av_pvalue:.4f}",
            "valid under continuous monitoring")

    if "revenue" in df.columns:
        st.markdown("<div class='section'>Revenue per user (secondary metric)</div>",
                    unsafe_allow_html=True)
        rc = df[df.variant == "control"]["revenue"].to_numpy()
        rt = df[df.variant == "treatment"]["revenue"].to_numpy()
        _, prev = stats.ttest_ind(rt, rc, equal_var=False)
        r = st.columns(3)
        with r[0]:
            kpi("Control ARPU", f"${rc.mean():.2f}")
        with r[1]:
            kpi("Treatment ARPU", f"${rt.mean():.2f}", f"{(rt.mean()/rc.mean()-1)*100:+.1f}%")
        with r[2]:
            kpi("Welch t-test p-value", f"{prev:.4f}")

# ============================================================================ PLANNER
with tab_plan:
    st.markdown("<div class='section'>Pre-experiment sample-size planner</div>",
                unsafe_allow_html=True)
    st.caption("How many users per variant do you need before you start?")
    p1, p2 = st.columns(2)
    base = p1.number_input("Baseline conversion rate", 0.001, 0.999, 0.10, 0.005, format="%.3f")
    mde_plan = p1.number_input("Minimum detectable effect (relative)", 0.005, 1.0, 0.05,
                               0.005, format="%.3f")
    alpha_plan = p2.number_input("Significance level (alpha)", 0.01, 0.10, 0.05, 0.01)
    power_plan = p2.number_input("Power", 0.50, 0.99, 0.80, 0.05)
    try:
        n = required_sample_size(base, mde_plan, alpha_plan, power_plan)
        cc = st.columns(2)
        with cc[0]:
            kpi("Required per variant", f"{n:,}", f"{2*n:,} total")
        with cc[1]:
            kpi("Detects", f"{mde_plan:.1%} lift",
                f"on a {base:.1%} baseline at {power_plan:.0%} power")
        mdes = np.linspace(max(0.01, mde_plan / 4), mde_plan * 3, 40)
        ns = [required_sample_size(base, m, alpha_plan, power_plan) for m in mdes]
        fig = go.Figure(go.Scatter(x=mdes * 100, y=ns, mode="lines",
                                   line=dict(color=PALETTE["ink"], width=3)))
        fig.add_vline(x=mde_plan * 100, line=dict(color=PALETTE["green"], dash="dot"),
                      annotation_text="your MDE")
        fig.update_layout(template="plotly_white", height=360,
                          xaxis_title="Minimum detectable effect (relative %)",
                          yaxis_title="Sample size per variant",
                          title="Smaller effects cost dramatically more data")
        st.plotly_chart(fig, use_container_width=True)
    except ValueError as e:
        st.error(str(e))

st.divider()
st.caption("Methodology: two-proportion z-test (pooled for testing, unpooled for the "
           "interval); mSPRT with a zero-mean normal mixture (Johari et al.; Lindon & "
           "Malek 2022) for always-valid inference. Built with Streamlit, scipy, "
           "statsmodels, plotly · source on GitHub.")
