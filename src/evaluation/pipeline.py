"""End-to-end experiment pipeline producing every file in reports/."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.analytics import classification, profiles
from src.analytics.curves import colour_curves, demand_estimates, size_curve_table
from src.config import LOC_IDS, Config
from src.data.generator import generate_world, realize_demand, seed_seq
from src.evaluation import figures as F
from src.evaluation import reporting as R
from src.evaluation.runner import POLICIES, make_plans, run_many
from src.evaluation.stats import contrasts, policy_table
from src.simulation.engine import simulate
from src.simulation.scenarios import SCENARIOS

KEY_METRICS = [
    "net_contribution",
    "net_contribution_ex_goodwill",
    "revenue_total",
    "gross_margin",
    "fill_rate",
    "stockout_rate",
    "lost_sales_units",
    "lost_sales_value",
    "sell_through_dtc",
    "inventory_turnover",
    "weeks_of_supply",
    "avg_inventory_units",
    "ending_inventory_units",
    "holding_cost",
    "markdown_cost",
    "excess_stock_cost",
    "goodwill_cost",
    "allocation_efficiency",
    "replenishment_units_ordered",
    "transfer_units",
]
PAIRS = [
    ("D_optimized", "C_forecast"),
    ("D_optimized", "A_equal"),
    ("D_optimized", "B_history"),
    ("C_forecast", "A_equal"),
    ("B_history", "A_equal"),
    ("D_optimized", "D_free_push"),
]

SWEEPS = {  # parameter -> (setter, values)
    "forecast_bias": (("opt", "forecast_bias"), [0.7, 0.85, 1.0, 1.15, 1.3]),
    "goodwill_rate": (("econ", "goodwill_rate"), [0.0, 0.15, 0.30, 0.50]),
    "markdown_pct": (("econ", "markdown_pct"), [0.10, 0.20, 0.30, 0.40, 0.50]),
    "holding_rate_weekly": (("econ", "holding_rate_weekly"), [0.003, 0.006, 0.012]),
    "dc_reserve_frac": (
        ("opt", "dc_reserve_frac"),
        [0.30, 0.40, 0.55, 0.70],
    ),  # <= ~0.25 is infeasible (pushable stock > capacity)
    "wholesale_share_mean": (("data", "wholesale_share_mean"), [0.0, 0.05, 0.11, 0.20]),
    "demand_volatility_alpha": (("data", "alpha_true"), [0.10, 0.20, 0.40]),
    "late_underage_share_phi": (("opt", "late_underage_share"), [0.0, 0.15, 0.30]),
    "store_ship_lead_weeks": (("rep", "ship_lead_store"), [1, 2, 3, 4]),
    "replenishment_budget_frac": (("rep", "budget_frac"), [0.0, 0.06, 0.12, 0.24]),
}


def _cfg_with(cfg: Config, group: str, name: str, value) -> Config:
    c = Config.from_dict(cfg.to_dict())
    if name == "wholesale_share_mean":
        c.data.wholesale_share_lo, c.data.wholesale_share_hi = 0.6 * value, 1.4 * value
    else:
        setattr(getattr(c, group), name, value)
    return c


def git_info() -> dict:
    def g(*a):
        try:
            return subprocess.check_output(["git", *a], text=True, stderr=subprocess.DEVNULL).strip()
        except Exception:
            return None

    return {
        "commit": g("rev-parse", "HEAD"),
        "branch": g("rev-parse", "--abbrev-ref", "HEAD"),
        "dirty": bool(g("status", "--porcelain")),
    }


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


# ------------------------------------------------------------------ demo world artefacts
def demo_artifacts(cfg: Config, out: Path, fig=True) -> dict:
    world = generate_world(cfg.sim.demo_seed, cfg)
    pub = world.public
    fc, prob, plans, solves = make_plans(pub, cfg, POLICIES)
    cat = pub.catalog
    rows = []
    for pol, X in plans.items():
        dc = pub.initial_supply - pub.wholesale_res - X.sum(1)
        for i in range(pub.S):
            for l in range(pub.L):
                if X[i, l] or pub.elig[i, l]:
                    rows.append(
                        (
                            pol,
                            cat.sku_id[i],
                            cat.product_id[i],
                            cat.style_id[i],
                            cat.category[i],
                            cat.colour[i],
                            cat["size"][i],
                            LOC_IDS[l],
                            int(X[i, l]),
                        )
                    )
            rows.append(
                (
                    pol,
                    cat.sku_id[i],
                    cat.product_id[i],
                    cat.style_id[i],
                    cat.category[i],
                    cat.colour[i],
                    cat["size"][i],
                    "DC_RESERVE",
                    int(dc[i]),
                )
            )
            rows.append(
                (
                    pol,
                    cat.sku_id[i],
                    cat.product_id[i],
                    cat.style_id[i],
                    cat.category[i],
                    cat.colour[i],
                    cat["size"][i],
                    "WHOLESALE",
                    int(pub.wholesale_res[i]),
                )
            )
    alloc = pd.DataFrame(
        rows, columns=["strategy", "sku_id", "product_id", "style_id", "category", "colour", "size", "location", "units"]
    )
    alloc["data_origin"] = "SIMULATED"
    alloc.to_csv(out / "allocation_plan.csv", index=False)
    # size / colour curves (truth column is simulator ground truth, for validation only)
    st = world.truth.size_share()
    ns = fc.size_share.shape[1]
    tbl = size_curve_table(fc.curves, truth_share=st)
    tbl["data_origin"] = "SIMULATED"
    tbl.to_csv(out / "size_curves.csv", index=False)
    de = demand_estimates(pub, cfg.econ.planner_elasticity)
    cc = colour_curves(pub, de)
    cc["data_origin"] = "SIMULATED"
    cc.to_csv(out / "colour_curves.csv", index=False)
    # simulate demo season with full ledger
    demand = realize_demand(world.truth, pub, seed_seq(cfg.sim.demo_seed, 10))
    delays = (seed_seq(cfg.sim.demo_seed, 11).random((pub.n_weeks, pub.S)) < cfg.rep.delay_prob).astype(int)
    sched, inv, ledgers = [], [], {}
    for pol, X in plans.items():
        r = simulate(pub, fc, X, demand, delays, cfg, record_ledger=True)
        ledgers[pol] = r
        for wk, s, l, q, arr in r.ships:
            sched.append((pol, wk, "dc_to_location", cat.sku_id[s], "DC", LOC_IDS[l], q, arr))
        for wk, s, q, arr_plan, arr_act, c in r.orders:
            sched.append((pol, wk, "supplier_order", cat.sku_id[s], "SUPPLIER", "DC", q, arr_act))
        for wk, s, a, b, q, arr in r.transfers:
            sched.append((pol, wk, "store_transfer", cat.sku_id[s], LOC_IDS[a], LOC_IDS[b], q, arr))
        for w in range(pub.n_weeks):
            inv.append(
                (
                    pol,
                    w + 1,
                    int(r.onhand_end[:, :, w].sum() + r.dc_end[:, w].sum()),
                    int(r.lost[:, :, : w + 1].sum()),
                    int(r.onhand_end[:, :5, w].sum()),
                    int(r.onhand_end[:, 5, w].sum()),
                    int(r.dc_end[:, w].sum()),
                )
            )
    sch = pd.DataFrame(sched, columns=["strategy", "week_decided", "movement", "sku_id", "from", "to", "units", "arrival_week"])
    sch["planned_supplier_lead_weeks"] = cfg.rep.supplier_lead_weeks
    sch["data_origin"] = "SIMULATED"
    sch.to_csv(out / "replenishment_schedule.csv", index=False)
    invdf = pd.DataFrame(inv, columns=["policy", "week", "on_hand_total", "lost_cum", "on_hand_stores", "on_hand_online", "dc"])
    invdf.to_csv(out / "inventory_evolution_demo.csv", index=False)
    led = pd.DataFrame(ledgers["D_optimized"].ledger, columns=["week", "sku_idx", "location_code", "movement", "units"])
    led["sku_id"] = cat.sku_id.to_numpy()[led.sku_idx]
    led.drop(columns="sku_idx").to_csv(out / "movement_ledger_demo_D.csv.gz", index=False)
    # analytics tables
    an = out / "analytics"
    an.mkdir(exist_ok=True)
    pr = profiles.store_profiles(pub)
    pr.to_csv(an / "store_profiles.csv", index=False)
    profiles.cluster_stores(pr).to_csv(an / "store_clusters.csv", index=False)
    classification.abc_xyz(pub, cfg.econ.planner_elasticity).to_csv(an / "abc_xyz_classification.csv", index=False)
    profiles.lifecycle(pub).to_csv(an / "product_lifecycle.csv", index=False)
    profiles.sell_through(pub).to_csv(an / "historical_sell_through.csv", index=False)
    profiles.seasonal_category_performance(pub).to_csv(an / "seasonal_category_performance.csv", index=False)
    profiles.assortment_comparison(pub).to_csv(an / "store_assortment_comparison.csv", index=False)
    # global-vs-local size curve accuracy against the simulator truth (validation of the estimators)
    cat_style = np.arange(ns) * 5 // ns
    acc = []
    from src.analytics.curves import size_mismatch_consequence, tvd

    for mode in ["global", "local_raw", "local_smoothed"]:
        sh = fc.curves[mode]
        err = np.array([[tvd(sh[l, s], st[l, cat_style[s]]) for s in range(ns)] for l in range(6)])
        acc.append({"curve": mode, "mean_tvd_to_true": err.mean(), "max_tvd_to_true": err.max()})
    pd.DataFrame(acc).to_csv(an / "size_curve_accuracy.csv", index=False)
    conseq = []
    vol = world.truth.mu_sc_loc.sum((0, 1))
    for l in range(6):
        for c in range(5):
            g = size_mismatch_consequence(st[l, c], fc.curves["cat_global"][c], float(vol[l]) / 5)
            s_ = size_mismatch_consequence(st[l, c], fc.curves["cat_local_smoothed"][l, c], float(vol[l]) / 5)
            conseq.append(
                {
                    "loc_id": LOC_IDS[l],
                    "category": ["Outerwear", "Knitwear", "Dresses", "Tops", "Trousers"][c],
                    "tvd_global_vs_true": g["tvd"],
                    "fill_rate_with_global_curve": g["fill_rate"],
                    "excess_share_with_global_curve": g["excess_share"],
                    "fill_rate_with_smoothed_local_curve": s_["fill_rate"],
                    "excess_share_with_smoothed_local_curve": s_["excess_share"],
                }
            )
    pd.DataFrame(conseq).to_csv(an / "size_mismatch_consequence.csv", index=False)
    if fig:
        F.save(F.size_distribution(tbl, "S03", "Outerwear"), out / "figures" / "size_distribution")
        F.save(F.inventory_evolution(invdf), out / "figures" / "inventory_evolution")
        F.save(F.allocation_heatmap(plans["D_optimized"], pub.style_of), out / "figures" / "store_allocation_heatmap", 900, 700)
    return {"world": world, "plans": plans, "fc": fc, "alloc": alloc, "solves": solves, "inv": invdf}


# ------------------------------------------------------------------ sensitivity
def sensitivity(cfg: Config, seeds, workers) -> tuple[pd.DataFrame, pd.DataFrame]:
    pol_rows, con_rows = [], []
    pols = ["A_equal", "B_history", "C_forecast", "D_optimized", "D_free_push"]
    for name, ((grp, attr), values) in SWEEPS.items():
        for v in values:
            c = _cfg_with(cfg, grp, attr, v)
            sim, solver, _ = run_many(seeds, c, ["normal"], pols, want_breakdown=False, workers=workers)
            pt = policy_table(
                sim,
                [
                    "net_contribution",
                    "fill_rate",
                    "stockout_rate",
                    "ending_inventory_units",
                    "initial_push_units",
                    "gross_margin",
                    "lost_sales_value",
                    "holding_cost",
                    "markdown_cost",
                ],
            )
            pt.insert(0, "value", v)
            pt.insert(0, "parameter", name)
            pol_rows.append(pt)
            cn = contrasts(sim, ["net_contribution", "fill_rate", "stockout_rate"], PAIRS)
            cn.insert(0, "value", v)
            cn.insert(0, "parameter", name)
            con_rows.append(cn)
            print(f"[sensitivity] {name}={v} done", flush=True)
    return pd.concat(pol_rows, ignore_index=True), pd.concat(con_rows, ignore_index=True)


def size_study(cfg: Config, seeds, workers) -> pd.DataFrame:
    rows = []
    for mode in ["global", "local_raw", "local_smoothed"]:
        sim, _, _ = run_many(
            seeds,
            cfg,
            ["normal", "incorrect_size_assumption"],
            ["C_forecast", "D_optimized"],
            want_breakdown=False,
            workers=workers,
            size_mode=mode,
        )
        sim["size_curve_mode"] = mode
        rows.append(sim)
    return pd.concat(rows, ignore_index=True)


# ------------------------------------------------------------------ summaries for reports
def summarise_sensitivity(pol: pd.DataFrame, con: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (prm, v), g in con[(con.metric == "net_contribution")].groupby(["parameter", "value"]):

        def gp(a, b):
            d = g[(g.policy_a == a) & (g.policy_b == b)]
            return d.iloc[0] if len(d) else None

        dc, ca, df = gp("D_optimized", "C_forecast"), gp("C_forecast", "A_equal"), gp("D_optimized", "D_free_push")
        npol = pol[(pol.parameter == prm) & (pol.value == v)].set_index("policy")
        rows.append(
            {
                "Parameter": prm,
                "Value": v,
                "Mean net contribution C (EUR)": f"{npol.loc['C_forecast', 'net_contribution']:,.0f}",
                "D - C [95% CI]": R.ci(dc.mean_diff, dc.ci_lo, dc.ci_hi),
                "D vs C": R.verdict(dc).split(";")[0],
                "C - A [95% CI]": R.ci(ca.mean_diff, ca.ci_lo, ca.ci_hi),
                "D - D-free [95% CI]": R.ci(df.mean_diff, df.ci_lo, df.ci_hi),
            }
        )
    return pd.DataFrame(rows)


def build_texts(pol, con, sens_pol, sens_con, size, meta) -> dict:
    facts = {"pol": pol, "con": con, "meta": meta}
    poor, rec, whl = [], [], []
    d = con[
        (con.metric == "net_contribution")
        & (con.policy_a == "D_optimized")
        & (con.policy_b == "D_free_push")
        & (con.scenario == "normal")
    ]
    if len(d):
        r = d.iloc[0]
        poor.append(
            f"- **Free-push ablation.** Letting the MILP also decide how much stock to keep in the warehouse (D-free) changes mean net contribution "
            f"by {R.ci(-r.mean_diff, -r.ci_hi, -r.ci_lo)} EUR versus the placement-only model D ({'worse' if r.mean_diff > 0 else 'better'} than D; "
            f"{R.verdict(r)} for D minus D-free). The model's expected-cost objective treats un-pushed stock as costless, whereas in the simulator "
            f"warehouse stock reaches stores only after a {2}-week lead time; the optimiser therefore holds back too much. "
            f"This is a *model-misspecification* failure, not a solver failure (the MILP is solved to proven optimality)."
        )
    dd = con[(con.metric == "net_contribution") & (con.policy_a == "D_optimized") & (con.policy_b == "C_forecast")]
    for _, r in dd[dd.ci_hi < 0].iterrows():
        poor.append(
            f"- **Scenario '{r.scenario}':** D is {R.ci(r.mean_diff, r.ci_lo, r.ci_hi)} EUR vs C (CI excludes 0 on the negative side)."
        )
    if sens_con is not None and len(sens_con):
        s = sens_con[
            (sens_con.metric == "net_contribution") & (sens_con.policy_a == "D_optimized") & (sens_con.policy_b == "C_forecast")
        ]
        neg = s[s.ci_hi < 0]
        for _, r in neg.iterrows():
            poor.append(
                f"- **Sensitivity {r.parameter} = {r.value}:** D - C = {R.ci(r.mean_diff, r.ci_lo, r.ci_hi)} EUR (CI excludes 0, D worse)."
            )
        flip = s[s.ci_lo > 0]
        if len(flip):
            poor.append(
                "- D beats C with CI excluding 0 at: " + "; ".join(f"{r.parameter}={r.value}" for _, r in flip.iterrows()) + "."
            )
        b = s[s.parameter == "forecast_bias"].sort_values("value")
        if len(b):
            poor.append(
                "- **Forecast bias** (planner level multiplier) D - C by bias: "
                + ", ".join(f"{r.value:g}: {r.mean_diff:,.0f}" for _, r in b.iterrows())
                + ". Both policies depend on the same forecast; a biased forecast hurts the optimiser's quantile logic and the proportional rule alike."
            )
    if not poor:
        poor.append(
            "- No scenario or sensitivity point showed D significantly worse than C; see the free-push ablation for the model's main weakness."
        )
    # recommendation lines per scenario
    for scen, g in pol.groupby("scenario"):
        best = g.sort_values("net_contribution", ascending=False).iloc[0]
        x = con[
            (con.scenario == scen)
            & (con.metric == "net_contribution")
            & (con.policy_a == "D_optimized")
            & (con.policy_b == "C_forecast")
        ].iloc[0]
        rec.append(
            f"- Scenario `{scen}`: best mean net contribution = {F.LABEL[best.policy]} ({best.net_contribution:,.0f} EUR); D - C = {R.ci(x.mean_diff, x.ci_lo, x.ci_hi)} EUR ({R.verdict(x)})."
        )
    facts["rec_lines"] = ["", "Per scenario:"] + rec
    # wholesale
    w = (
        sens_pol[(sens_pol.parameter == "wholesale_share_mean") & (sens_pol.policy == "C_forecast")].sort_values("value")
        if sens_pol is not None
        else pd.DataFrame()
    )
    if len(w) > 1:
        slope = np.polyfit(w.value.astype(float) * 100, w.net_contribution, 1)[0]
        whl.append(
            f"- Across wholesale shares {', '.join(f'{v:.0%}' for v in w.value)} the mean net contribution under policy C was "
            f"{', '.join(f'{x:,.0f}' for x in w.net_contribution)} EUR (linear slope {slope:,.0f} EUR per +1 percentage point of wholesale share)."
        )
        whl.append(
            "- Wholesale units are sold at a fixed 50% of retail with zero demand risk; DTC units earn a higher unit margin only when they actually sell. "
            "The slope above is the simulator's net answer under its assumptions; it depends on the DTC sell-through level, so it should be re-estimated with real sell-through."
        )
    else:
        whl.append("- Wholesale sensitivity was not run in this configuration.")
    facts["wholesale_lines"] = whl
    facts["poor_text"] = poor
    return facts


# ------------------------------------------------------------------ main pipeline
def run_pipeline(
    cfg: Config,
    out: str | Path = "reports",
    eval_seeds=None,
    scen_names=None,
    policies=None,
    do_sensitivity=True,
    sens_seeds=None,
    do_size=True,
    fig=True,
    tag="full",
) -> dict:
    t0 = time.time()
    out = Path(out)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    eval_seeds = list(eval_seeds if eval_seeds is not None else cfg.sim.eval_seeds)
    sens_seeds = list(sens_seeds if sens_seeds is not None else cfg.sim.sens_seeds)
    scen_names = list(scen_names or [s.name for s in SCENARIOS])
    policies = list(policies or POLICIES)
    assert not set(eval_seeds) & set(cfg.sim.dev_seeds), "evaluation seeds must be disjoint from development seeds"
    assert not set(sens_seeds) & (set(cfg.sim.dev_seeds) | set(eval_seeds)), "sensitivity seeds must be separate"
    git = git_info()
    timings = {}

    t = time.time()
    demo = demo_artifacts(cfg, out, fig)
    timings["demo_artifacts_s"] = time.time() - t

    t = time.time()
    sim, solver, bd = run_many(eval_seeds, cfg, scen_names, policies, want_breakdown=True)
    timings["evaluation_s"] = time.time() - t
    sim.to_csv(out / "simulation_results.csv", index=False)
    solver.to_csv(out / "solver_results.csv", index=False)
    bds = (
        bd.drop(columns=["seed"]).groupby(["scenario", "policy", "dimension", "key"]).agg(["mean", "std"]).reset_index()
        if len(bd)
        else pd.DataFrame()
    )
    if len(bds):
        bds.columns = ["_".join(c).strip("_") for c in bds.columns]
        bds.to_csv(out / "breakdown_by_dimension.csv", index=False)
    pol = policy_table(sim, KEY_METRICS)
    pol.to_csv(out / "policy_comparison.csv", index=False)
    con = contrasts(
        sim,
        ["net_contribution", "fill_rate", "stockout_rate", "lost_sales_value", "ending_inventory_units", "revenue_total"],
        PAIRS,
    )
    con.to_csv(out / "policy_contrasts.csv", index=False)

    sens_pol = sens_con = size = None
    if do_sensitivity:
        t = time.time()
        sens_pol, sens_con = sensitivity(cfg, sens_seeds, cfg.sim.n_workers)
        sens_pol.to_csv(out / "sensitivity_analysis.csv", index=False)
        sens_con.to_csv(out / "sensitivity_contrasts.csv", index=False)
        timings["sensitivity_s"] = time.time() - t
    if do_size:
        t = time.time()
        size = size_study(cfg, sens_seeds, cfg.sim.n_workers)
        size.to_csv(out / "size_curve_study_runs.csv", index=False)
        timings["size_study_s"] = time.time() - t

    meta = {
        "n_eval_seeds": len(eval_seeds),
        "eval_seed_range": f"{min(eval_seeds)}-{max(eval_seeds)}",
        "dev_seed_range": f"{min(cfg.sim.dev_seeds)}-{max(cfg.sim.dev_seeds)}",
        "sens_seed_range": f"{min(sens_seeds)}-{max(sens_seeds)}",
        "n_scenarios": len(scen_names),
        "scenarios": scen_names,
        "policies": policies,
        "n_runs": len(sim),
    }
    facts = build_texts(pol, con, sens_pol, sens_con, size, meta)
    facts["solver"], facts["sens"], facts["size"] = solver, sens_pol, size
    if sens_pol is not None:
        facts["sens_summary"] = summarise_sensitivity(sens_pol, sens_con)
    if size is not None:
        sp = policy_table(
            size.assign(scenario=size.scenario + " | " + size.size_curve_mode),
            ["net_contribution", "fill_rate", "ending_inventory_units"],
        )
        sp["size_curve"] = sp.scenario.str.split(" \\| ").str[1]
        sp["scenario"] = sp.scenario.str.split(" \\| ").str[0]
        sp.to_csv(out / "size_curve_study.csv", index=False)
        facts["size_summary"] = pd.DataFrame(
            {
                "Scenario": sp.scenario,
                "Policy": sp.policy.map(F.LABEL),
                "Size curve": sp.size_curve,
                "Net contribution EUR [95% CI]": [
                    R.ci(r.net_contribution, r.net_contribution_ci_lo, r.net_contribution_ci_hi) for _, r in sp.iterrows()
                ],
                "Fill rate": sp.fill_rate.map("{:.3f}".format),
                "Ending inv.": sp.ending_inventory_units.map("{:,.0f}".format),
            }
        ).sort_values(["Scenario", "Policy"])
    (out / "evaluation_report.md").write_text(R.evaluation_report(facts))
    (out / "business_recommendations.md").write_text(R.recommendations(facts))

    if fig:
        F.save(F.strategy_comparison(pol), out / "figures" / "strategy_comparison")
        F.save(F.stockout_comparison(pol), out / "figures" / "stockout_comparison", 1100, 560)
        F.save(F.confidence_intervals(con), out / "figures" / "simulation_confidence_intervals", 1000, 600)
        if sens_pol is not None:
            F.save(F.margin_sensitivity(sens_pol), out / "figures" / "margin_sensitivity", 1300, 750)

    # metrics.json
    nrm = pol[pol.scenario == "normal"].set_index("policy")
    metrics = {
        "DISCLOSURE": "All results are from a simulation on SYNTHETIC data; they are not realised commercial savings.",
        "design": {**meta, "tag": tag},
        "config_hash": cfg.hash(),
        "normal_scenario": {
            p: {
                m: {
                    "mean": float(nrm.loc[p, m]),
                    "ci95_lo": float(nrm.loc[p, f"{m}_ci_lo"]),
                    "ci95_hi": float(nrm.loc[p, f"{m}_ci_hi"]),
                }
                for m in KEY_METRICS
            }
            for p in nrm.index
        },
        "paired_differences_normal": {
            f"{r.policy_a}-{r.policy_b}|{r.metric}": {
                "mean_diff": r.mean_diff,
                "ci95_lo": r.ci_lo,
                "ci95_hi": r.ci_hi,
                "p_value": r.p_value,
            }
            for r in con[con.scenario == "normal"].itertuples()
        },
        "solver": {
            "n_solves": int(len(solver)),
            "n_proven_optimal": int(solver.proven_optimal.sum()),
            "status_counts": solver.status.value_counts().to_dict(),
            "max_relative_gap": float(solver.relative_gap.max()),
            "runtime_s": {
                "mean": float(solver.runtime_s.mean()),
                "median": float(solver.runtime_s.median()),
                "p95": float(solver.runtime_s.quantile(0.95)),
                "max": float(solver.runtime_s.max()),
            },
            "runtime_s_D_optimized_mean": float(solver[solver.policy == "D_optimized"].runtime_s.mean()),
        },
        "scenario_best_policy_by_net_contribution": pol.sort_values("net_contribution", ascending=False)
        .groupby("scenario")
        .policy.first()
        .to_dict(),
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, default=float))
    timings["total_s"] = time.time() - t0
    import duckdb
    import ortools
    import plotly
    import scipy
    import sklearn

    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git": git,
        "tag": tag,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "sklearn": sklearn.__version__,
            "ortools": ortools.__version__,
            "duckdb": duckdb.__version__,
            "plotly": plotly.__version__,
        },
        "config": cfg.to_dict(),
        "config_hash": cfg.hash(),
        "seeds": {
            "development": list(cfg.sim.dev_seeds),
            "evaluation": eval_seeds,
            "sensitivity": sens_seeds,
            "demo": cfg.sim.demo_seed,
        },
        "scenarios": scen_names,
        "policies": policies,
        "n_simulation_runs": int(len(sim)),
        "timings_s": timings,
        "data_origin": "SIMULATED (no real observations used; VISUELLE 2.0 not obtainable here)",
        "outputs_sha256": {},
    }
    for p in sorted(out.glob("*.csv")) + sorted(out.glob("*.json")) + sorted(out.glob("*.md")):
        if p.name != "run_manifest.json":
            manifest["outputs_sha256"][p.name] = sha256(p)
    (out / "run_manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    return {
        "sim": sim,
        "solver": solver,
        "pol": pol,
        "con": con,
        "sens_pol": sens_pol,
        "sens_con": sens_con,
        "size": size,
        "metrics": metrics,
        "demo": demo,
    }
