"""Fashion allocation decision-support app.  Run:  streamlit run app/streamlit_app.py
ALL DATA IS SIMULATED. Results are model outputs, not realised commercial savings."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402
import plotly.express as px  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from src.analytics.curves import size_curve_table  # noqa: E402
from src.config import CATEGORIES, LOC_IDS, LOC_NAMES, SIZES  # noqa: E402
from src.evaluation.dashboard_logic import STRATS, run_dashboard_scenario  # noqa: E402
from src.evaluation.figures import LABEL, PAL  # noqa: E402

st.set_page_config(page_title="Fashion Inventory Allocation", layout="wide")
st.title("Fashion inventory allocation & replenishment - decision support")
st.warning(
    "SIMULATED DATA: every number here comes from a synthetic retail simulator. Results are model outputs under "
    "stated assumptions, not realised commercial savings."
)

with st.sidebar:
    st.header("Scenario controls")
    seed = st.number_input("World seed", 1, 10_000, 42)
    total_units = st.slider("Inventory budget (units to allocate)", 4_000, 14_000, 10_000, 500)
    dc_reserve = st.slider("Warehouse (DC) reserve share", 0.0, 0.7, 0.40, 0.05)
    st.subheader("Demand assumptions")
    demand_mult = st.slider(
        "True demand vs expectation", 0.6, 1.5, 1.0, 0.05, help="Unforeseen demand level shift in the simulated season."
    )
    bias = st.slider(
        "Planner forecast adjustment",
        0.6,
        1.5,
        1.0,
        0.05,
        help="Set equal to the demand slider to let the optimiser 'believe' the shift and re-plan.",
    )
    st.subheader("Markdown scenario")
    md_start = st.slider("Markdown start week", 6, 12, 10)
    md_pct = st.slider("Markdown depth", 0.0, 0.6, 0.20, 0.05)
    st.subheader("Commercial")
    wholesale = st.slider("Wholesale reservation (mean share of buy)", 0.0, 0.30, 0.11, 0.01)
    goodwill = st.slider("Lost-sales goodwill cost (share of price)", 0.0, 0.6, 0.15, 0.05)
    n_draws = st.slider("Monte Carlo demand draws", 2, 20, 6)
    st.subheader("Filters")
    stores = st.multiselect("Locations", LOC_IDS, default=LOC_IDS, format_func=lambda x: f"{x} {LOC_NAMES[LOC_IDS.index(x)]}")
    cats = st.multiselect("Categories", CATEGORIES, default=CATEGORIES)
    sizes_f = st.multiselect("Sizes", SIZES, default=SIZES)
    focus = st.selectbox("Strategy in focus", STRATS, index=3, format_func=lambda s: LABEL[s])


@st.cache_data(show_spinner="Optimising and simulating ...", max_entries=8)
def compute(seed, total_units, dc_reserve, demand_mult, bias, md_start, md_pct, wholesale, goodwill, n_draws):
    return run_dashboard_scenario(
        seed=seed,
        demand_mult=demand_mult,
        n_draws=n_draws,
        total_units=total_units,
        dc_reserve=dc_reserve,
        forecast_bias=bias,
        md_start=md_start,
        md_pct=md_pct,
        wholesale_mean=wholesale,
        goodwill=goodwill,
    )


res = compute(
    int(seed),
    int(total_units),
    float(dc_reserve),
    float(demand_mult),
    float(bias),
    int(md_start),
    float(md_pct),
    float(wholesale),
    float(goodwill),
    int(n_draws),
)
if "error" in res:
    st.error(res["error"])
    st.stop()

pub, plans, M, A = res["world"].public, res["plans"], res["metrics"], res["alloc"]
mask = A.location.isin(stores) & A.category.isin(cats) & A["size"].isin(sizes_f)
Af = A[mask]

tabs = st.tabs(
    [
        "Strategy comparison",
        "Allocation heatmap",
        "Size & colour curves",
        "Inventory evolution",
        "Replenishment schedule",
        "Stock-out risk",
        "Margin & markdown",
        "Download",
    ]
)

with tabs[0]:
    g = M.groupby("strategy")
    summ = pd.DataFrame(
        {
            "Net contribution (EUR)": g.net_contribution.mean(),
            "Fill rate": g.fill_rate.mean(),
            "Stock-out rate": g.stockout_rate.mean(),
            "Sell-through (DTC)": g.sell_through_dtc.mean(),
            "Lost sales (EUR)": g.lost_sales_value.mean(),
            "Ending inventory (units)": g.ending_inventory_units.mean(),
            "Holding cost (EUR)": g.holding_cost.mean(),
            "Markdown cost (EUR)": g.markdown_cost.mean(),
            "Initial push (units)": g.initial_push_units.mean(),
        }
    ).loc[STRATS]
    summ.index = [LABEL[i] for i in summ.index]
    st.dataframe(
        summ.style.format("{:,.3f}", subset=["Fill rate", "Stock-out rate", "Sell-through (DTC)"]).format(
            "{:,.0f}",
            subset=[
                "Net contribution (EUR)",
                "Lost sales (EUR)",
                "Ending inventory (units)",
                "Holding cost (EUR)",
                "Markdown cost (EUR)",
                "Initial push (units)",
            ],
        ),
        use_container_width=True,
    )
    c1, c2 = st.columns(2)
    sd = g.net_contribution.std().loc[STRATS].fillna(0)
    c1.plotly_chart(
        go.Figure(
            go.Bar(
                x=[LABEL[s] for s in STRATS],
                y=g.net_contribution.mean().loc[STRATS],
                error_y=dict(type="data", array=sd.values),
                marker_color=[PAL[s] for s in STRATS],
            ),
            layout=dict(title="Simulated net contribution (EUR), +-1 sd over draws", template="plotly_white"),
        ),
        use_container_width=True,
    )
    c2.plotly_chart(
        go.Figure(
            go.Bar(x=[LABEL[s] for s in STRATS], y=g.fill_rate.mean().loc[STRATS], marker_color=[PAL[s] for s in STRATS]),
            layout=dict(title="Simulated fill rate", template="plotly_white", yaxis=dict(range=[0.7, 1])),
        ),
        use_container_width=True,
    )
    sv = res["solves"][0][1] if res["solves"] else None
    if sv is not None:
        st.caption(
            f"MILP: status **{sv.status}** (proven optimal: {sv.proven_optimal}); objective {sv.objective:,.0f}; "
            f"best bound {sv.best_bound:,.0f}; relative gap {sv.gap:.2e}; runtime {sv.runtime_s:.1f}s; "
            f"{sv.n_vars} variables ({sv.n_int} integer/binary), {sv.n_cons} constraints."
        )
    st.caption(
        f"{res['n_draws']} Monte Carlo demand draws; strategy differences within a few thousand EUR are typically inside the noise - see the repository's 30-seed evaluation for confidence intervals."
    )

with tabs[1]:
    sub = Af[Af.strategy == focus]
    piv = sub.pivot_table(index="style_id", columns="location", values="units", aggfunc="sum").reindex(
        columns=[l for l in LOC_IDS if l in stores]
    )
    fig = px.imshow(piv, text_auto=True, aspect="auto", color_continuous_scale="Blues", labels=dict(color="units"))
    fig.update_layout(title=f"Initial allocation (units) - {LABEL[focus]}", template="plotly_white", height=650)
    st.plotly_chart(fig, use_container_width=True)
    st.write(
        f"Allocated now: **{int(sub.units.sum()):,}** units of {int(pub.initial_supply.sum()):,} bought "
        f"({int(pub.wholesale_res.sum()):,} reserved for wholesale; remainder stays in the warehouse)."
    )

with tabs[2]:
    fc = res["fc"]
    tbl = size_curve_table(fc.curves, truth_share=res["world"].truth.size_share())
    c1, c2 = st.columns(2)
    loc = c1.selectbox("Store", LOC_IDS, index=2)
    cat = c2.selectbox("Category", CATEGORIES, index=0)
    d = tbl[(tbl.loc_id == loc) & (tbl.category == cat)]
    f2 = go.Figure()
    for col, nm, colr in [
        ("global_share", "Global", "#999"),
        ("local_raw_share", "Local raw", "#E69F00"),
        ("local_smoothed_share", "Local smoothed", "#0072B2"),
        ("true_share_SIMULATED_GROUND_TRUTH", "True (simulator)", "#000"),
    ]:
        f2.add_trace(go.Bar(x=d["size"], y=d[col], name=nm, marker_color=colr))
    f2.update_layout(barmode="group", title="Size distribution", template="plotly_white")
    st.plotly_chart(f2, use_container_width=True)
    colr = px.bar(
        Af[Af.strategy == focus].groupby(["location", "colour"]).units.sum().reset_index(),
        x="location",
        y="units",
        color="colour",
        title="Allocated units by colour and location (filters applied)",
        template="plotly_white",
    )
    st.plotly_chart(colr, use_container_width=True)

with tabs[3]:
    inv = res["inventory"]
    ii = inv.groupby(["strategy", "week"]).on_hand.agg(["mean", "min", "max"]).reset_index()
    f3 = go.Figure()
    for s in STRATS:
        x = ii[ii.strategy == s]
        f3.add_trace(go.Scatter(x=x.week, y=x["mean"], name=LABEL[s], line=dict(color=PAL[s], width=3 if s == focus else 1.5)))
    f3.update_layout(title="Units on hand (stores + online + DC), mean over draws", xaxis_title="week", template="plotly_white")
    st.plotly_chart(f3, use_container_width=True)
    lc = inv.groupby(["strategy", "week"]).lost_cum.mean().reset_index()
    st.plotly_chart(
        px.line(lc, x="week", y="lost_cum", color="strategy", title="Cumulative lost sales (units)", template="plotly_white"),
        use_container_width=True,
    )

with tabs[4]:
    sc = res["schedule"]
    sc = sc[sc.strategy == focus]
    st.write("First simulated draw. Supplier orders arrive only after the lead time (plus occasional unplanned delay).")
    st.dataframe(sc.sort_values(["week_decided", "movement"]), use_container_width=True, height=400)
    st.bar_chart(sc.groupby(["week_decided", "movement"]).units.sum().unstack(fill_value=0))

with tabs[5]:
    sub = Af[Af.strategy == focus]
    pivs = sub.pivot_table(index="category", columns="location", values="stockout_probability", aggfunc="mean")
    st.plotly_chart(
        px.imshow(
            pivs,
            text_auto=".2f",
            aspect="auto",
            color_continuous_scale="Reds",
            zmin=0,
            zmax=1,
            title="Share of draws in which a SKU-location had lost sales (mean over SKUs)",
        ),
        use_container_width=True,
    )
    top = sub.sort_values("stockout_probability", ascending=False).head(15)
    st.dataframe(top[["sku_id", "location", "units", "stockout_probability"]], use_container_width=True)

with tabs[6]:
    st.write(
        "Markdown scenario controls are in the sidebar (start week and depth). Net contribution per strategy at the current setting:"
    )
    mm = M.groupby("strategy")[["markdown_cost", "excess_stock_cost", "net_contribution", "gross_margin"]].mean().loc[STRATS]
    mm.index = [LABEL[i] for i in mm.index]
    st.dataframe(mm.style.format("{:,.0f}"), use_container_width=True)
    st.caption(
        "Re-run with different markdown depth/start to see the effect; the full sweep over markdown depth is in reports/sensitivity_analysis.csv."
    )

with tabs[7]:
    out = Af[(Af.strategy == focus) & (Af.units > 0)].drop(columns=["strategy"])
    st.write(f"{len(out):,} allocation lines for {LABEL[focus]} (filters applied).")
    st.download_button(
        "Download allocation recommendations (CSV)",
        out.to_csv(index=False).encode(),
        file_name="allocation_recommendations.csv",
        mime="text/csv",
    )
    st.download_button(
        "Download replenishment schedule (CSV)",
        res["schedule"][res["schedule"].strategy == focus].to_csv(index=False).encode(),
        file_name="replenishment_schedule.csv",
        mime="text/csv",
    )
