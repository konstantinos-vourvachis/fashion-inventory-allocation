"""Computation behind the Streamlit app (UI-free so it can be unit-tested). All data is SIMULATED."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import LOC_IDS, Config
from src.data.generator import generate_world, realize_demand, seed_seq
from src.evaluation.metrics import compute_metrics
from src.evaluation.runner import make_plans
from src.optimization.problem import InfeasibleAllocationError
from src.simulation.engine import simulate

STRATS = ["A_equal", "B_history", "C_forecast", "D_optimized"]


def build_cfg(
    total_units=10_000,
    dc_reserve=0.40,
    forecast_bias=1.0,
    md_start=10,
    md_pct=0.20,
    wholesale_mean=0.11,
    goodwill=0.15,
    holding=0.006,
) -> Config:
    c = Config()
    c.data.total_units = int(total_units)
    c.opt.dc_reserve_frac = float(dc_reserve)
    c.opt.forecast_bias = float(forecast_bias)
    c.econ.markdown_start_week = int(md_start)
    c.econ.markdown_pct = float(md_pct)
    c.data.wholesale_share_lo, c.data.wholesale_share_hi = 0.6 * wholesale_mean, 1.4 * wholesale_mean
    c.econ.goodwill_rate = float(goodwill)
    c.econ.holding_rate_weekly = float(holding)
    c.opt.milp_time_limit_s = 20
    return c


def run_dashboard_scenario(seed=42, demand_mult=1.0, n_draws=8, strategies=STRATS, **cfg_kw) -> dict:
    cfg = build_cfg(**cfg_kw)
    world = generate_world(int(seed), cfg)
    pub = world.public
    try:
        fc, prob, plans, solves = make_plans(pub, cfg, list(strategies))
    except InfeasibleAllocationError as e:
        return {"error": "The commercial restrictions are infeasible for these inputs: " + "; ".join(e.reasons[:5])}
    S, L, W = pub.S, pub.L, pub.n_weeks
    rows, inv, so, sched = [], [], {s: np.zeros((S, L)) for s in plans}, []
    for k in range(int(n_draws)):
        demand = realize_demand(world.truth, pub, seed_seq(seed, 100 + k), demand_mult=demand_mult)
        delays = (seed_seq(seed, 200 + k).random((W, S)) < cfg.rep.delay_prob).astype(int)
        for s, X in plans.items():
            r = simulate(pub, fc, X, demand, delays, cfg, record_ledger=False)
            m = compute_metrics(pub, r, cfg)
            rows.append({"draw": k, "strategy": s, **m})
            so[s] += r.lost.sum(2) > 0
            for w in range(W):
                inv.append(
                    (s, k, w + 1, int(r.onhand_end[:, :, w].sum() + r.dc_end[:, w].sum()), int(r.lost[:, :, : w + 1].sum()))
                )
            if k == 0:
                for wk, sk, l, q, arr in r.ships:
                    sched.append((s, wk, "DC -> location", pub.catalog.sku_id[sk], "DC", LOC_IDS[l], q, arr))
                for wk, sk, q, ap, aa, c in r.orders:
                    sched.append((s, wk, "supplier order", pub.catalog.sku_id[sk], "SUPPLIER", "DC", q, aa))
                for wk, sk, a, b, q, arr in r.transfers:
                    sched.append((s, wk, "store transfer", pub.catalog.sku_id[sk], LOC_IDS[a], LOC_IDS[b], q, arr))
    alloc = []
    cat = pub.catalog
    for s, X in plans.items():
        d = pd.DataFrame(
            {
                "strategy": s,
                "sku_id": np.repeat(cat.sku_id, L),
                "product_id": np.repeat(cat.product_id, L),
                "style_id": np.repeat(cat.style_id, L),
                "category": np.repeat(cat.category, L),
                "colour": np.repeat(cat.colour, L),
                "size": np.repeat(cat["size"], L),
                "location": np.tile(LOC_IDS, S),
                "units": X.ravel(),
                "stockout_probability": (so[s] / int(n_draws)).ravel(),
            }
        )
        alloc.append(d[np.tile(pub.elig.ravel(), 1)])
    return {
        "cfg": cfg,
        "world": world,
        "fc": fc,
        "plans": plans,
        "solves": solves,
        "metrics": pd.DataFrame(rows),
        "inventory": pd.DataFrame(inv, columns=["strategy", "draw", "week", "on_hand", "lost_cum"]),
        "alloc": pd.concat(alloc, ignore_index=True),
        "schedule": pd.DataFrame(
            sched, columns=["strategy", "week_decided", "movement", "sku_id", "from", "to", "units", "arrival_week"]
        ),
        "n_draws": int(n_draws),
    }
