"""Run with python -m streamlit run app.py from the repository root."""

import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.metrics import choose, simulate, validation_winner

st.set_page_config(page_title="Uplift Modelling", page_icon="📈", layout="wide")
ROOT = Path(__file__).resolve().parent / "reports"
COLORS = {
    "T-learner": "#007568",
    "S-learner": "#5755BC",
    "Response": "#C15D21",
    "Random": "#75838B",
}

st.markdown(
    """
<style>
.block-container {max-width:1250px;padding:3rem 2rem 2rem;}
h1, h2, h3 {letter-spacing:-.035em;}
.eyebrow {color:#087267;font-size:.75rem;font-weight:750;letter-spacing:.13em}
[data-testid="stMetric"] {background:white;border:1px solid #DDE6E8;
 padding:14px 18px;border-radius:12px;}
[data-testid="stMetricValue"] {font-size:1.8rem;font-weight:600;}
[data-testid="stMetricValue"] > div {white-space:normal;overflow-wrap:anywhere;}
[data-testid="stMetricLabel"] p {color:#48616A;font-size:.85rem;}
.stTabs [data-baseweb="tab-list"] {gap:2rem;}
@media(max-width:950px){
  .block-container {padding:3rem 1.2rem 1rem;}
  [data-testid="stMetric"] {padding:12px 10px;}
  [data-testid="stMetricValue"] {font-size:1.14rem;}
  [data-testid="stMetricLabel"] p {font-size:.8rem;}
  [data-testid="stHorizontalBlock"] {flex-wrap:wrap;}
  [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {min-width:215px;}
}
</style>""",
    unsafe_allow_html=True,
)


def chart(data, column, label, at=None):
    fig = go.Figure()
    for name, group in data.groupby("strategy", sort=False):
        fig.add_trace(
            go.Scatter(
                x=group.reach,
                y=group[column],
                mode="lines",
                name=name,
                line={
                    "color": COLORS[name],
                    "width": 2 if name == "Random" else 3,
                    "dash": "dot" if name == "Random" else "solid",
                },
                hovertemplate="%{y:,.2f}<extra>%{fullData.name}</extra>",
            )
        )
    if at is not None:
        fig.add_vline(x=at, line_dash="dot", line_color="#8BA4AC")
    fig.update_layout(
        height=390,
        margin={"l": 10, "r": 15, "t": 30, "b": 15},
        hovermode="x unified",
        legend={"orientation": "h", "y": 1.03, "yanchor": "bottom", "x": 0},
        plot_bgcolor="white",
        paper_bgcolor="rgba(0,0,0,0)",
        font={"color": "#263F49"},
        xaxis={"tickformat": ".0%", "title": "Share of eligible audience", "gridcolor": "#EEF1F3"},
        yaxis={"title": label, "gridcolor": "#DFE8EA", "zerolinecolor": "#AEBFC7"},
    )
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


def kpis(items):
    for col, (label, value) in zip(st.columns(len(items)), items):
        col.metric(label, value)


required = ("run.json", "curves.csv", "metrics.csv", "experiment.csv", "balance.csv", "paired.csv")
missing = [name for name in required if not (ROOT / name).is_file()]
if missing:
    st.warning(
        f"Missing report files — {', '.join(missing)}. Restore the reports folder or follow the README rebuild steps."
    )
    st.stop()
meta = json.loads((ROOT / "run.json").read_text())
e = meta["experiment"]
all_curves = pd.read_csv(ROOT / "curves.csv")
test = all_curves[all_curves.split == "test"]
valid = all_curves[all_curves.split == "validation"]
metrics = pd.read_csv(ROOT / "metrics.csv")
stats = pd.read_csv(ROOT / "experiment.csv")
winner = validation_winner(metrics)
st.markdown(
    '<div class="eyebrow">CRITEO &nbsp; / &nbsp; ADVERTISING EXPERIMENTS</div>',
    unsafe_allow_html=True,
)
st.title("Uplift Modelling")
st.write("Who should receive an ad when the campaign can reach only part of the audience?")
rank, plan, ab = st.tabs(["Targeting performance", "Budget planner", "Experiment"])
with rank:
    reach = st.slider("Audience reached", 5, 100, 20, step=5, format="%d%%") / 100
    values = test[test.reach == reach].set_index("strategy")
    point, baseline = values.loc[winner], values.loc["Random"]
    kpis(
        [
            ("Validation pick", winner),
            ("Extra conversions", f"{point.gain:,.1f}"),
            ("Random targeting", f"{baseline.gain:,.1f}"),
            ("Vs random", f"{point.gain - baseline.gain:+,.1f}"),
        ]
    )
    st.caption(
        f"Estimated conversions attributable to assignment per 100,000 eligible users "
        f"at {reach:.0%} reach. Test set only. Pointwise 95% interval for {winner} "
        f"gain is {point.lower:.1f} to {point.upper:.1f}."
    )
    left, right = st.columns([1.8, 1])
    with left:
        view = st.radio(
            "Curve",
            ["Cumulative gain", "Gain above random"],
            horizontal=True,
            label_visibility="collapsed",
        )
        if view == "Cumulative gain":
            chart(test, "gain", "Extra conversions per 100k", reach)
        else:
            random_gain = test[test.strategy == "Random"].set_index("reach").gain
            centered = test.assign(qini=test.gain - test.reach.map(random_gain))
            chart(centered, "qini", "Gain above random per 100k", reach)
    with right:
        st.subheader("Ranking quality")
        board = metrics[metrics.split == "test"].set_index("strategy")[["auuc", "qini"]]
        board.columns = ["AUUC", "Qini area"]
        st.dataframe(board.style.format("{:.2f}"), width="stretch")
        st.caption(
            "AUUC measures the area under the gain curve. Qini area subtracts "
            "the random line. Higher is better. Both use the same per-100k scale."
        )
        st.write(
            "**T-learner** fits one model per arm. **S-learner** uses one shared "
            "model with assignment as an input. **Response** ranks by predicted "
            "conversion under treatment."
        )
    if reach == 0.2:
        pair = pd.read_csv(ROOT / "paired.csv").set_index("comparator").loc["S-learner"]
        st.info(
            f"Response minus S-learner at 20% reach is {pair.difference:+.2f} "
            f"conversions per 100,000. The paired 95% bootstrap interval runs "
            f"from {pair.lower:+.2f} to {pair.upper:+.2f}. "
            + (
                "Neither has a clear advantage at this reach."
                if pair.lower <= 0 <= pair.upper
                else "The interval excludes zero."
            )
        )
    with st.expander("Inspect results at this reach"):
        st.dataframe(values[["n1", "n0", "y1", "y0", "gain", "lower", "upper"]].round(2))
        st.caption(
            "n1 and n0 count treated and control users. y1 and y0 count conversions. "
            "Random targeting is an expectation, so it has no selected rows."
        )
    st.download_button(
        "Download gain curves", (ROOT / "curves.csv").read_bytes(), "uplift-curves.csv", "text/csv"
    )
with plan:
    st.subheader("Allocate a fixed budget")
    st.caption(
        "Illustrative USD inputs. Every assigned user incurs the cost. "
        "Margin is per incremental conversion before advertising cost."
    )
    a, b, c, d = st.columns(4)
    users = a.number_input("Eligible users", 1000, 100000000, 100000, 1000)
    budget = b.number_input("Budget ($)", 0.0, 100000000.0, 2000.0, 100.0)
    cost = c.number_input("Cost per user ($)", 0.0, 100.0, 0.10, 0.01, format="%.3f")
    margin = d.number_input("Unit margin ($)", 0.0, 100000.0, 100.0, 5.0)
    pick = choose(simulate(valid, users, cost, margin), budget)
    sim = simulate(test, users, cost, margin)
    sim["eligible_users"] = users
    sim["budget"] = budget
    sim["cost_per_user"] = cost
    sim["unit_margin"] = margin
    sim["affordable"] = sim.spend <= budget + 1e-8
    sim["selected"] = (sim.reach == pick.reach) & (sim.strategy == pick.strategy)
    result = sim[sim.selected].iloc[0]
    if result.contacts:
        st.write(
            f"**{pick.strategy} · {pick.reach:.0%} reach** selected on validation. "
            "The figures below use held-out test data."
        )
    else:
        st.write("**Hold the budget.** No affordable policy beats zero spend on validation.")
    roi = f"{result.net / result.spend:.1%}" if result.spend else "N/A"
    kpis(
        [
            ("Users targeted", f"{result.contacts:,.0f}"),
            ("Spend", f"${result.spend:,.0f}"),
            ("Estimated net", f"${result.net:,.0f}"),
            ("Estimated ROI", roi),
        ]
    )
    st.caption(
        f"Estimated extra conversions {result.incremental:,.1f} · "
        f"Approximate 95% net interval ${result.net_low:,.0f} to ${result.net_high:,.0f}. "
        "This interval holds unit economics fixed."
    )
    st.subheader("Net contribution by reach")
    chart(sim, "net", "Illustrative net contribution ($)", pick.reach)
    st.caption(
        "The chart includes unaffordable reaches for context. Only affordable points "
        "in 5% steps, including zero, enter the validation search."
    )
    st.download_button(
        "Download scenario", sim.to_csv(index=False), "budget-scenario.csv", "text/csv"
    )
with ab:
    st.subheader("Conversion by assignment")
    kpis(
        [
            ("Users", f"{meta['rows']:,}"),
            ("Treatment", f"{e['treated']:.3%}"),
            ("Control", f"{e['control']:.3%}"),
            ("Difference", f"{100 * e['effect']:+.4f} pp"),
        ]
    )
    st.write(
        f"Full-sample difference in proportions, 95% interval "
        f"**{100 * e['lower']:.4f} to {100 * e['upper']:.4f} percentage points**. "
        f"Two-sided pooled z-test p = {e['p_value']:.3g}."
    )
    st.dataframe(
        stats.drop(columns="invalid").style.format(
            {
                "users": "{:,.0f}",
                "conversions": "{:,.0f}",
                "conversion_rate": "{:.4%}",
                "visit_rate": "{:.3%}",
                "exposure_rate": "{:.3%}",
            }
        ),
        hide_index=True,
        width="stretch",
    )
    st.write(
        "Treatment means assignment to advertising. Exposure occurs after assignment. "
        "Conditioning on exposure could bias the comparison. Only f0 through f11 "
        "are customer features."
    )
    st.write(
        "The 60/20/20 split separates fitting, policy selection and final evaluation. "
        "This table describes all three groups, while ranking results use test users only."
    )
    with st.expander("How similar were the treatment and control groups?"):
        balance = pd.read_csv(ROOT / "balance.csv")
        largest = balance.loc[balance.standardized_difference.abs().idxmax()]
        st.write(
            f"The largest difference in means was {abs(largest.standardized_difference):.3f} "
            f"standard deviations for **{largest.feature}**. Similar averages alone cannot "
            "rule out differences within subgroups or across campaigns."
        )
        st.dataframe(balance.round(4), hide_index=True, width="stretch")
st.divider()
st.caption(
    "Criteo Uplift v2.1 · Non-uniform privacy sampling changes observed effects. "
    "Treat these results as a benchmark. Validate a campaign with a fresh randomized test."
)
