"""Plotly figures (colour-blind-safe Okabe-Ito palette). PNG export via kaleido when a browser is available."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.config import CATEGORIES, LOC_NAMES

PAL = {"A_equal": "#999999", "B_history": "#E69F00", "C_forecast": "#0072B2", "D_optimized": "#D55E00", "D_free_push": "#CC79A7"}
LABEL = {
    "A_equal": "A equal",
    "B_history": "B history",
    "C_forecast": "C forecast",
    "D_optimized": "D MILP",
    "D_free_push": "D-free (ablation)",
}
LAYOUT = dict(template="plotly_white", font=dict(family="Arial", size=13), margin=dict(l=70, r=30, t=70, b=60))


def save(fig: go.Figure, path: Path, w=1000, h=560):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(path.with_suffix(".html")), include_plotlyjs="cdn")
    os.environ.setdefault("BROWSER_PATH", "/opt/pw-browsers/chromium")
    try:
        fig.write_image(str(path.with_suffix(".png")), width=w, height=h, scale=2)
    except Exception as exc:  # no browser available -> keep the HTML only
        print(f"[figures] PNG export skipped for {path.name}: {exc!r}"[:200])


def strategy_comparison(pol: pd.DataFrame, scen="normal") -> go.Figure:
    d = pol[pol.scenario == scen].copy()
    fig = make_subplots(rows=1, cols=3, subplot_titles=("Net contribution (EUR)", "Fill rate", "Ending inventory (units)"))
    for k, (m, scale) in enumerate([("net_contribution", 1), ("fill_rate", 1), ("ending_inventory_units", 1)], 1):
        for _, r in d.iterrows():
            fig.add_trace(
                go.Bar(
                    x=[LABEL[r.policy]],
                    y=[r[m]],
                    marker_color=PAL[r.policy],
                    showlegend=False,
                    error_y=dict(
                        type="data", symmetric=False, array=[r[f"{m}_ci_hi"] - r[m]], arrayminus=[r[m] - r[f"{m}_ci_lo"]]
                    ),
                ),
                row=1,
                col=k,
            )
    lo = d.net_contribution_ci_lo.min()
    fig.update_yaxes(range=[lo * 0.97, d.net_contribution_ci_hi.max() * 1.01], row=1, col=1)
    fig.update_yaxes(range=[d.fill_rate_ci_lo.min() - 0.01, d.fill_rate_ci_hi.max() + 0.01], row=1, col=2)
    fig.update_layout(title=f"Strategy comparison - scenario '{scen}' (mean over seeds, 95% CI) - SIMULATED data", **LAYOUT)
    return fig


def size_distribution(tbl: pd.DataFrame, loc="S03", cat="Outerwear") -> go.Figure:
    d = tbl[(tbl.loc_id == loc) & (tbl.category == cat)]
    fig = go.Figure()
    for col, name, color in [
        ("global_share", "Global curve", "#999999"),
        ("local_raw_share", "Local raw", "#E69F00"),
        ("local_smoothed_share", "Local smoothed", "#0072B2"),
        ("true_share_SIMULATED_GROUND_TRUTH", "True (simulator ground truth)", "#000000"),
    ]:
        if col in d:
            fig.add_trace(go.Bar(x=d["size"], y=d[col], name=name, marker_color=color))
    fig.update_layout(
        barmode="group",
        title=f"Size distribution - {cat}, store {loc} (estimated from simulated history)",
        yaxis_title="share of demand",
        **LAYOUT,
    )
    return fig


def inventory_evolution(inv: pd.DataFrame) -> go.Figure:
    fig = make_subplots(
        rows=1, cols=2, subplot_titles=("Units on hand (stores + online + DC), end of week", "Cumulative lost sales (units)")
    )
    for pol, g in inv.groupby("policy"):
        g = g.sort_values("week")
        fig.add_trace(
            go.Scatter(x=g.week, y=g.on_hand_total, name=LABEL[pol], mode="lines+markers", line=dict(color=PAL[pol])),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(x=g.week, y=g.lost_cum, name=LABEL[pol], mode="lines", showlegend=False, line=dict(color=PAL[pol])),
            row=1,
            col=2,
        )
    fig.update_xaxes(title_text="week", dtick=1)
    fig.update_layout(title="Inventory evolution - one simulated season (demo seed)", **LAYOUT)
    return fig


def allocation_heatmap(X: np.ndarray, style_of: np.ndarray, title="Initial allocation (units) - strategy D") -> go.Figure:
    ns = style_of.max() + 1
    M = np.zeros((ns, X.shape[1]))
    np.add.at(M, style_of, X)
    fig = go.Figure(
        go.Heatmap(
            z=M,
            x=LOC_NAMES,
            y=[f"ST{s:02d} ({CATEGORIES[s * 5 // ns][:4]})" for s in range(ns)],
            colorscale="Blues",
            text=M.astype(int),
            texttemplate="%{text}",
            colorbar=dict(title="units"),
        )
    )
    fig.update_layout(title=title, yaxis=dict(autorange="reversed"), **LAYOUT)
    return fig


def stockout_comparison(pol: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    for p, g in pol.groupby("policy"):
        fig.add_trace(
            go.Bar(
                x=g.scenario,
                y=g.stockout_rate,
                name=LABEL[p],
                marker_color=PAL[p],
                error_y=dict(
                    type="data",
                    symmetric=False,
                    array=g.stockout_rate_ci_hi - g.stockout_rate,
                    arrayminus=g.stockout_rate - g.stockout_rate_ci_lo,
                ),
            )
        )
    fig.update_layout(
        barmode="group",
        title="Stock-out rate by scenario (share of SKU-location-weeks with demand that lost sales)",
        yaxis_title="stock-out rate",
        xaxis_tickangle=-25,
        **LAYOUT,
    )
    return fig


def margin_sensitivity(sens: pd.DataFrame) -> go.Figure:
    params = list(sens.parameter.unique())
    fig = make_subplots(rows=2, cols=(len(params) + 1) // 2, subplot_titles=params)
    for k, prm in enumerate(params):
        r, c = divmod(k, (len(params) + 1) // 2)
        d = sens[sens.parameter == prm]
        for pol, g in d.groupby("policy"):
            g = g.sort_values("value")
            fig.add_trace(
                go.Scatter(
                    x=g.value.astype(float),
                    y=g.net_contribution,
                    name=LABEL[pol],
                    mode="lines+markers",
                    line=dict(color=PAL[pol]),
                    showlegend=(k == 0),
                ),
                row=r + 1,
                col=c + 1,
            )
    fig.update_layout(
        title="Net contribution (EUR) vs assumption - sensitivity analysis (SIMULATED)",
        height=700,
        **{k: v for k, v in LAYOUT.items()},
    )
    return fig


def confidence_intervals(con: pd.DataFrame, metric="net_contribution") -> go.Figure:
    d = con[(con.metric == metric)]
    fig = go.Figure()
    for (a, b), g in d.groupby(["policy_a", "policy_b"]):
        fig.add_trace(
            go.Scatter(
                x=g.mean_diff,
                y=g.scenario,
                mode="markers",
                name=f"{LABEL[a]} - {LABEL[b]}",
                error_x=dict(type="data", symmetric=False, array=g.ci_hi - g.mean_diff, arrayminus=g.mean_diff - g.ci_lo),
            )
        )
    fig.add_vline(x=0, line_dash="dash", line_color="black")
    fig.update_layout(
        title="Paired difference in net contribution (EUR), 95% CI across seeds", xaxis_title="EUR per season", **LAYOUT
    )
    return fig
