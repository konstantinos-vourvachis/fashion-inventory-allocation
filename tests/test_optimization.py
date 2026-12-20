import copy

import numpy as np
import pytest

from src.config import ONLINE
from src.optimization.milp import solve_allocation, strategy_optimized
from src.optimization.problem import InfeasibleAllocationError, build_problem, check_feasibility, validate_plan
from src.optimization.strategies import strategy_equal, strategy_forecast, strategy_history


@pytest.mark.parametrize("k", ["A", "B", "C", "D"])
def test_valid_integer_plans(prob, plans, k):
    X = plans[k]
    assert np.issubdtype(X.dtype, np.integer) and (X >= 0).all()
    assert validate_plan(prob, X) == []
    assert (X.sum(1) <= prob.U).all()  # never exceeds available stock
    pub = prob.public
    assert (X.sum(1) + pub.wholesale_res <= pub.initial_supply).all()
    assert X.sum() <= (pub.initial_supply - pub.wholesale_res).sum()


@pytest.mark.parametrize("k", ["A", "B", "C", "D"])
def test_capacity_eligibility_warehouse_wholesale(prob, plans, k):
    X, pub = plans[k], prob.public
    assert (X.sum(0) <= pub.capacity + 1e-9).all()  # store capacity
    assert (X[~pub.elig] == 0).all()  # assortment eligibility
    dc = pub.initial_supply - pub.wholesale_res - X.sum(1)  # warehouse stock after push
    assert (dc >= np.ceil((pub.initial_supply - pub.wholesale_res) * prob.cfg.opt.dc_reserve_frac) - 1).all()
    assert (dc >= 0).all()
    # conservation of the initial buy: allocation + DC + wholesale == supply, wholesale untouched
    assert ((X.sum(1) + dc + pub.wholesale_res) == pub.initial_supply).all()
    assert X[:, ONLINE].sum() >= prob.cfg.opt.online_min_share * X.sum() - 1


def test_display_rules(prob, plans):
    o = prob.cfg.opt
    for k, X in plans.items():
        for sc, j, ids in prob.groups(mandatory_only=True):
            assert X[ids, j].sum() >= o.display_min_units and (X[ids, j] >= 1).sum() >= o.display_min_sizes


def test_milp_reports_honest_status(prob, plans):
    res = solve_allocation(prob, time_limit_s=30)
    assert res.status in ("OPTIMAL", "FEASIBLE")
    assert np.isfinite(res.objective) and np.isfinite(res.best_bound) and res.runtime_s > 0
    assert res.best_bound <= res.objective + 1e-6
    assert res.proven_optimal == (res.status == "OPTIMAL" and res.gap <= 1e-6)
    short = solve_allocation(prob, time_limit_s=0.05, rel_gap=1e-12)
    if short.X is not None and short.gap > 1e-6:
        assert short.status == "FEASIBLE" and not short.proven_optimal  # never label a gap-solution optimal


def test_milp_beats_or_matches_heuristic_in_its_own_objective(prob, plans):
    res = solve_allocation(prob, time_limit_s=30, hint=plans["C"])
    from src.optimization.milp import expected_cell_cost

    o = prob.cfg.opt

    def obj(X):
        v = 0.0
        for i in range(prob.S):
            for j in range(prob.L):
                if prob.elig[i, j]:
                    v += expected_cell_cost(
                        prob.mu_early[i, j],
                        prob.mu_H[i, j],
                        prob.fc.alpha,
                        prob.cu[i],
                        prob.co[i],
                        X[i, j],
                        o.late_underage_share,
                    )
        share = prob.mu_H.sum(0) / prob.mu_H.sum()
        v += o.imbalance_lambda * np.abs(X.sum(0) - share * X.sum()).sum()
        return v

    assert obj(res.X) <= obj(plans["C"]) + 1e-3
    assert abs(obj(res.X) - res.objective) < 1e-3 * abs(res.objective)  # model objective is evaluated consistently


def test_infeasible_wholesale_exceeds_supply(world, fc, cfg):
    pub = copy.copy(world.public)
    pub.wholesale_res = pub.initial_supply + 1
    p = build_problem(pub, fc, cfg)
    assert check_feasibility(p)
    with pytest.raises(InfeasibleAllocationError):
        strategy_equal(p)
    with pytest.raises(InfeasibleAllocationError):
        strategy_optimized(p)
    assert solve_allocation(p).status == "PRECHECK_INFEASIBLE"


def test_infeasible_capacity_below_mandatory_display(world, fc, cfg):
    pub = copy.copy(world.public)
    pub.capacity = np.array([10.0, 900, 750, 650, 600, 2600])
    p = build_problem(pub, fc, cfg)
    assert any("capacity" in r for r in check_feasibility(p))
    for f in (strategy_forecast, strategy_history):
        with pytest.raises(InfeasibleAllocationError):
            f(p)


def test_solver_proves_infeasibility_when_precheck_cannot(world, fc, cfg):
    """online share 95% with tiny online capacity is infeasible against mandatory store displays; only the solver sees it."""
    c = copy.deepcopy(cfg)
    c.opt.online_min_share = 0.95
    pub = copy.copy(world.public)
    pub.capacity = np.array([1100.0, 900, 750, 650, 600, 200])
    p = build_problem(pub, fc, c)
    res = solve_allocation(p, time_limit_s=30)
    assert res.status == "INFEASIBLE" and res.X is None
    with pytest.raises(InfeasibleAllocationError):
        strategy_optimized(p)


def test_zero_inventory(world, fc, cfg, demand, delays):
    pub = copy.copy(world.public)
    pub.initial_supply = np.zeros(pub.S, int)
    pub.wholesale_res = np.zeros(pub.S, int)
    pub.supplier_avail = np.zeros(pub.S, int)
    p = build_problem(pub, fc, cfg)
    assert p.U.sum() == 0
    X = strategy_forecast(p) if not check_feasibility(p) else None
    X = np.zeros((pub.S, pub.L), int) if X is None else X
    assert X.sum() == 0
    from src.evaluation.metrics import compute_metrics
    from src.simulation.engine import simulate

    r = simulate(pub, fc, X, demand, delays, cfg)
    m = compute_metrics(pub, r, cfg)
    assert r.sales.sum() == 0 and r.lost.sum() == demand.sum()
    assert m["fill_rate"] == 0.0 and m["sell_through_dtc"] == 0.0 and m["net_contribution"] <= 0 + 1e-9
