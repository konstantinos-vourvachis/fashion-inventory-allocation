"""Seed-level evaluation: world -> planner inputs -> allocation plans -> common-random-number simulations."""

from __future__ import annotations

import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from src.analytics.forecast import fit_forecast
from src.config import Config
from src.data.generator import generate_world, realize_demand, seed_seq
from src.data.schema import PublicData
from src.evaluation.metrics import breakdowns, compute_metrics
from src.optimization.milp import SolveResult, solve_allocation
from src.optimization.problem import AllocationProblem, InfeasibleAllocationError, build_problem
from src.optimization.strategies import strategy_equal, strategy_forecast, strategy_history
from src.simulation.engine import simulate
from src.simulation.scenarios import SCEN_BY_NAME, apply_planning_changes, unplanned_discount

POLICIES = ["A_equal", "B_history", "C_forecast", "D_optimized", "D_free_push"]
POLICY_LABEL = {
    "A_equal": "A: equal allocation",
    "B_history": "B: historical-sales proportional",
    "C_forecast": "C: forecast proportional",
    "D_optimized": "D: MILP optimised placement",
    "D_free_push": "D-free: MILP incl. hold-back decision (ablation)",
}


def make_plans(public: PublicData, cfg: Config, policies, size_mode=None, bias=None):
    """Build the planner view and every requested plan. Uses ONLY planner-visible data."""
    fc = fit_forecast(public, cfg, size_mode=size_mode, bias=bias)
    prob = build_problem(public, fc, cfg)
    plans, solves = {}, []
    heur = {"A_equal": strategy_equal, "B_history": strategy_history, "C_forecast": strategy_forecast}
    for pol in policies:
        if pol in heur:
            plans[pol] = heur[pol](prob)
    hint = plans.get("C_forecast")
    if hint is None and any(p.startswith("D") for p in policies):
        hint = strategy_forecast(prob)
    for pol in policies:
        if pol == "D_optimized":
            res = solve_allocation(prob, hint=hint, force_full_push=True)
        elif pol == "D_free_push":
            res = solve_allocation(prob, hint=hint, force_full_push=False)
        else:
            continue
        solves.append((pol, res))
        if res.X is None:
            raise InfeasibleAllocationError([res.note or res.status])
        plans[pol] = res.X
    return fc, prob, plans, solves


def solver_row(seed, scen_key, pol, res: SolveResult, prob: AllocationProblem) -> dict:
    return {
        "seed": seed,
        "plan_variant": scen_key,
        "policy": pol,
        "status": res.status,
        "proven_optimal": res.proven_optimal,
        "objective": res.objective,
        "best_bound": res.best_bound,
        "relative_gap": res.gap,
        "runtime_s": res.runtime_s,
        "n_variables": res.n_vars,
        "n_integer_variables": res.n_int,
        "n_constraints": res.n_cons,
        "units_pushed": int(res.X.sum()) if res.X is not None else np.nan,
        "pushable_units": int(prob.U.sum()),
        "note": res.note,
    }


def run_seed(
    seed: int, cfg_dict: dict, scen_names: list[str], policies: list[str], want_breakdown=True, size_mode=None, bias=None
) -> dict:
    cfg = Config.from_dict(cfg_dict)
    world = generate_world(seed, cfg)
    rows, solver_rows, bd_rows = [], [], []
    variants: dict = {}
    for si, name in enumerate(scen_names):
        scen = SCEN_BY_NAME[name]
        key = scen.plan_key
        if key not in variants:
            pub_v = apply_planning_changes(world.public, scen, cfg)
            fc, prob, plans, solves = make_plans(pub_v, cfg, policies, size_mode, bias)
            variants[key] = (pub_v, fc, prob, plans)
            for pol, res in solves:
                solver_rows.append(solver_row(seed, key, pol, res, prob))
        pub_v, fc, prob, plans = variants[key]
        # identical latent demand and supplier-delay draws for every policy (common random numbers)
        demand = realize_demand(
            world.truth,
            pub_v,
            seed_seq(seed, 10),
            demand_mult=scen.demand_mult,
            size_tilt=scen.size_tilt,
            unplanned_disc=unplanned_discount(scen, pub_v),
        )
        delays = (seed_seq(seed, 11).random((pub_v.n_weeks, pub_v.S)) < cfg.rep.delay_prob).astype(int)
        for pol in policies:
            r = simulate(pub_v, fc, plans[pol], demand, delays, cfg, lead_shift=scen.lead_shift, record_ledger=False)
            m = compute_metrics(pub_v, r, cfg)
            rows.append({"seed": seed, "scenario": name, "policy": pol, **m})
            if want_breakdown:
                b = breakdowns(pub_v, r, cfg)
                b.insert(0, "policy", pol)
                b.insert(0, "scenario", name)
                b.insert(0, "seed", seed)
                bd_rows.append(b)
    return {
        "rows": rows,
        "solver": solver_rows,
        "breakdown": pd.concat(bd_rows, ignore_index=True) if bd_rows else pd.DataFrame(),
    }


def _worker(args):
    return run_seed(*args)


def run_many(seeds, cfg: Config, scen_names, policies, want_breakdown=True, workers=None, size_mode=None, bias=None):
    workers = workers or cfg.sim.n_workers
    args = [(int(s), cfg.to_dict(), list(scen_names), list(policies), want_breakdown, size_mode, bias) for s in seeds]
    if workers <= 1 or len(args) == 1:
        outs = [_worker(a) for a in args]
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as ex:
            outs = list(ex.map(_worker, args))
    sim = pd.DataFrame([r for o in outs for r in o["rows"]])
    solver = pd.DataFrame([r for o in outs for r in o["solver"]])
    bd = pd.concat([o["breakdown"] for o in outs], ignore_index=True) if want_breakdown else pd.DataFrame()
    return sim, solver, bd
