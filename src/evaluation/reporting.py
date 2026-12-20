"""Markdown reports generated from MEASURED results only. Verdict wording depends on the confidence intervals."""

from __future__ import annotations

import pandas as pd

from src.evaluation.figures import LABEL

NOTE = (
    "> **All numbers in this document come from a SIMULATION on SYNTHETIC data. They are model outputs under stated "
    "assumptions, not realised commercial savings, and must not be read as evidence of real-world gains.**"
)


def eur(x):
    return f"{x:,.0f}"


def ci(m, lo, hi, f="{:,.0f}"):
    return f"{f.format(m)} [{f.format(lo)}, {f.format(hi)}]"


def verdict(row) -> str:
    if row.ci_lo > 0:
        return "higher; 95% CI excludes 0"
    if row.ci_hi < 0:
        return "lower; 95% CI excludes 0"
    return "not distinguishable from 0 (95% CI spans 0)"


def md_table(df: pd.DataFrame, floatfmt=None) -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(out)


def headline_table(pol: pd.DataFrame, scen="normal") -> pd.DataFrame:
    d = pol[pol.scenario == scen]
    rows = []
    for _, r in d.iterrows():
        rows.append(
            {
                "Policy": LABEL[r.policy],
                "Net contribution EUR [95% CI]": ci(r.net_contribution, r.net_contribution_ci_lo, r.net_contribution_ci_hi),
                "Revenue EUR": eur(r.revenue_total),
                "Fill rate": f"{r.fill_rate:.3f}",
                "Stock-out rate": f"{r.stockout_rate:.3f}",
                "Sell-through (DTC)": f"{r.sell_through_dtc:.3f}",
                "Lost sales EUR": eur(r.lost_sales_value),
                "Ending inv. units": f"{r.ending_inventory_units:,.0f}",
                "Holding EUR": eur(r.holding_cost),
                "Markdown EUR": eur(r.markdown_cost),
                "Alloc. efficiency": f"{r.allocation_efficiency:.3f}",
            }
        )
    return pd.DataFrame(rows)


def contrast_table(con: pd.DataFrame, scen="normal", metric="net_contribution", f="{:,.0f}") -> pd.DataFrame:
    d = con[(con.scenario == scen) & (con.metric == metric)]
    rows = []
    for _, r in d.iterrows():
        rows.append(
            {
                "Contrast": f"{LABEL[r.policy_a]} - {LABEL[r.policy_b]}",
                "Mean diff [95% t-CI]": ci(r.mean_diff, r.ci_lo, r.ci_hi, f),
                "Bootstrap CI": f"[{f.format(r.boot_lo)}, {f.format(r.boot_hi)}]",
                "p (paired t)": f"{r.p_value:.3g}",
                "Seeds A better": f"{r.share_seeds_a_better:.0%}",
                "Reading": verdict(r),
            }
        )
    return pd.DataFrame(rows)


def scenario_matrix(pol: pd.DataFrame, metric: str, f="{:,.0f}") -> pd.DataFrame:
    p = pol.pivot(index="scenario", columns="policy", values=metric)
    p = p[[c for c in LABEL if c in p.columns]]
    p.columns = [LABEL[c] for c in p.columns]
    return p.map(lambda v: f.format(v)).reset_index()


def solver_summary(solver: pd.DataFrame) -> pd.DataFrame:
    g = solver.groupby("policy")
    return (
        pd.DataFrame(
            {
                "solves": g.size(),
                "proven OPTIMAL": g.proven_optimal.sum(),
                "FEASIBLE only": g.apply(lambda d: (d.status == "FEASIBLE").sum(), include_groups=False),
                "INFEASIBLE/other": g.apply(lambda d: (~d.status.isin(["OPTIMAL", "FEASIBLE"])).sum(), include_groups=False),
                "max rel. gap": g.relative_gap.max().map("{:.2e}".format),
                "mean runtime s": g.runtime_s.mean().round(2),
                "p95 runtime s": g.runtime_s.quantile(0.95).round(2),
                "max runtime s": g.runtime_s.max().round(2),
                "variables": g.n_variables.mean().round(0),
                "integer vars": g.n_integer_variables.mean().round(0),
                "constraints": g.n_constraints.mean().round(0),
            }
        )
        .reset_index()
        .rename(columns={"policy": "Model"})
    )


def evaluation_report(facts: dict) -> str:
    pol, con, solver, sens, size, meta = (facts[k] for k in ("pol", "con", "solver", "sens", "size", "meta"))
    L = [
        "# Evaluation report",
        "",
        NOTE,
        "",
        "## 1. Design",
        "",
        "- Data: fully **simulated** retail world (see README 'Simulated data disclosure'). VISUELLE 2.0 was investigated but its files are not obtainable without the authors' download form, so **no real observations are used**.",
        f"- Evaluation seeds: **{meta['n_eval_seeds']}** held-out seeds ({meta['eval_seed_range']}). Development seeds ({meta['dev_seed_range']}) were used for all design decisions and never for reporting.",
        f"- Scenarios: **{meta['n_scenarios']}** ({', '.join(meta['scenarios'])}). Policies: {', '.join(LABEL[p] for p in meta['policies'])}.",
        f"- Simulation runs: {meta['n_runs']:,} (= {meta['n_scenarios']} scenarios x {meta['n_eval_seeds']} seeds x {len(meta['policies'])} policies). Within every seed x scenario all policies face the **same** latent demand and supplier-delay draws (common random numbers); differences are paired across seeds.",
        "- Allocation strategies differ only in the initial placement of the same pushable stock; all policies then use the identical weekly replenishment engine, forecast and budget.",
        "",
        "## 2. Normal scenario - policy comparison",
        "",
        md_table(headline_table(pol)),
        "",
        "### Paired differences (normal scenario)",
        "",
        md_table(contrast_table(con)),
        "",
        "Fill rate differences:",
        "",
        md_table(contrast_table(con, metric="fill_rate", f="{:.4f}")),
        "",
        "Stock-out rate differences:",
        "",
        md_table(contrast_table(con, metric="stockout_rate", f="{:.4f}")),
        "",
        "## 3. All scenarios",
        "",
        "Mean net contribution (EUR):",
        "",
        md_table(scenario_matrix(pol, "net_contribution")),
        "",
        "Mean fill rate:",
        "",
        md_table(scenario_matrix(pol, "fill_rate", "{:.3f}")),
        "",
        "Mean stock-out rate:",
        "",
        md_table(scenario_matrix(pol, "stockout_rate", "{:.3f}")),
        "",
        "Mean ending inventory (units):",
        "",
        md_table(scenario_matrix(pol, "ending_inventory_units")),
        "",
        "### Paired net-contribution differences by scenario",
        "",
    ]
    for a, b in [("D_optimized", "C_forecast"), ("D_optimized", "A_equal"), ("C_forecast", "A_equal")]:
        d = con[(con.metric == "net_contribution") & (con.policy_a == a) & (con.policy_b == b)]
        t = pd.DataFrame(
            {
                "Scenario": d.scenario,
                f"{LABEL[a]} - {LABEL[b]} EUR [95% CI]": [ci(r.mean_diff, r.ci_lo, r.ci_hi) for _, r in d.iterrows()],
                "p": d.p_value.map("{:.3g}".format),
                "Reading": [verdict(r) for _, r in d.iterrows()],
            }
        )
        L += [md_table(t), ""]
    L += [
        "## 4. Optimisation solver results",
        "",
        md_table(solver_summary(solver)),
        "",
        "`OPTIMAL` is only reported when the solver proves optimality (relative gap <= 1e-6); anything else is labelled `FEASIBLE` with its gap.",
        "",
    ]
    if sens is not None and len(sens):
        L += [
            "## 5. Sensitivity analysis",
            "",
            f"Seeds: {facts['meta']['sens_seed_range']} (separate from development and evaluation seeds); scenario 'normal'.",
            "",
        ]
        sm = facts["sens_summary"]
        L += [md_table(sm), "", "Full table: `reports/sensitivity_analysis.csv`.", ""]
    if size is not None and len(size):
        L += ["## 6. Size-curve study (consequence of incorrect size distributions)", "", md_table(facts["size_summary"]), ""]
    L += ["## 7. Where the optimiser does poorly or is assumption-sensitive", ""] + facts["poor_text"] + [""]
    L += [
        "## 8. Limitations",
        "",
        "- Synthetic world: demand, elasticities, costs, store behaviour and forecast errors are all assumptions chosen by the author; results show how the policies behave **in this simulator**, not in a real business.",
        "- One simulator family generates both history and the planning season, so forecast quality is optimistic relative to real retail.",
        "- The replenishment engine is identical for all policies; conclusions about allocation do not transfer to other replenishment rules without re-running.",
        "- Economic parameters (margins, goodwill, salvage, holding) are assumptions; see sensitivity table.",
        "- Allocation efficiency and fill rate are computed from simulated latent demand, which is unobservable in reality.",
        "",
    ]
    return "\n".join(L)


def recommendations(facts: dict) -> str:
    pol, con = facts["pol"], facts["con"]
    f = facts

    def row(a, b, scen="normal", m="net_contribution"):
        d = con[(con.scenario == scen) & (con.metric == m) & (con.policy_a == a) & (con.policy_b == b)]
        return d.iloc[0]

    dc, da, ca = row("D_optimized", "C_forecast"), row("D_optimized", "A_equal"), row("C_forecast", "A_equal")
    best = pol[pol.scenario == "normal"].sort_values("net_contribution", ascending=False).iloc[0].policy
    L = [
        "# Business recommendations (from simulated evidence)",
        "",
        NOTE,
        "",
        "These recommendations follow from the simulated results in `evaluation_report.md`. They describe what the "
        "simulator suggests under its assumptions; validate any of them on real data before acting.",
        "",
        "## 1. Which allocation logic",
        "",
        f"- In the normal scenario the highest mean net contribution was **{LABEL[best]}**.",
        f"- Forecast-proportional (C) vs equal split (A): {ci(ca.mean_diff, ca.ci_lo, ca.ci_hi)} EUR per season ({verdict(ca)}).",
        f"- MILP placement (D) vs forecast-proportional (C): {ci(dc.mean_diff, dc.ci_lo, dc.ci_hi)} EUR per season ({verdict(dc)}).",
        f"- MILP placement (D) vs equal split (A): {ci(da.mean_diff, da.ci_lo, da.ci_hi)} EUR per season ({verdict(da)}).",
        "",
    ]
    L += f["rec_lines"]
    L += [
        "",
        "## 2. Availability vs excess stock",
        "",
        "The commercial trade-off is quantified in the evaluation report: each extra unit placed in a store reduces the "
        "chance of a lost sale but raises holding cost and end-of-season write-down/markdown exposure. In this simulator "
        "the cost of a lost sale (margin plus goodwill) is several times the cost of carrying a surplus unit, "
        "so planners should lean towards availability, but only up to the forecast-driven quantile; "
        "the free-push ablation shows that withholding stock in the warehouse is *not* free when replenishment is slow.",
        "",
    ]
    L += ["## 3. Wholesale vs DTC", "", *f["wholesale_lines"], ""]
    L += [
        "## 4. Caveats",
        "",
        "- Based entirely on synthetic data; no real commercial saving is claimed.",
        "- Re-run `make evaluate` with your own cost, lead-time and capacity assumptions in `configs/` before using any number.",
        "",
    ]
    return "\n".join(L)
