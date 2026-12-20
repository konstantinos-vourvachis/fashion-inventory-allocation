from pathlib import Path

import numpy as np

from src.config import Config
from src.evaluation.runner import run_seed
from src.optimization.problem import build_problem
from src.simulation.engine import simulate

ROOT = Path(__file__).resolve().parents[1]


def test_planner_modules_never_reference_truth_or_latent_demand():
    """AST check: no identifier/import in planner packages refers to Truth, latent demand or the demand realiser."""
    import ast

    banned = {"Truth", "truth", "hist_latent_demand", "realize_demand", "latent_demand"}
    for pkg in ["src/optimization", "src/analytics"]:
        for f in (ROOT / pkg).rglob("*.py"):
            tree = ast.parse(f.read_text())
            names = set()
            for n in ast.walk(tree):
                if isinstance(n, ast.Name):
                    names.add(n.id)
                elif isinstance(n, ast.Attribute):
                    names.add(n.attr)
                elif isinstance(n, (ast.ImportFrom, ast.Import)):
                    names |= {a.name for a in n.names} | {getattr(n, "module", "") or ""}
                elif isinstance(n, ast.arg):
                    names.add(n.arg)
            assert not (names & banned), f"{f} references {names & banned}"


def test_decision_function_signature_has_no_demand_input():
    import inspect

    from src.simulation.engine import decide

    params = set(inspect.signature(decide).parameters)
    assert not {p for p in params if "demand" in p or "truth" in p or "latent" in p}
    assert "realize_demand" not in inspect.getsource(decide)


def test_plans_independent_of_truth_and_future_demand(world, cfg, plans):
    """Perturb ALL latent quantities (truth + history latent); the plans computed from public data must not change."""
    import copy

    from src.analytics.forecast import fit_forecast
    from src.optimization.strategies import strategy_forecast

    w2 = copy.deepcopy(world)
    rng = np.random.default_rng(0)
    w2.truth.mu_sc_loc = w2.truth.mu_sc_loc * rng.uniform(0.2, 3, w2.truth.mu_sc_loc.shape)
    w2.truth.hist_latent_demand = w2.truth.hist_latent_demand * 5
    fc2 = fit_forecast(w2.public, cfg)
    p2 = build_problem(w2.public, fc2, cfg)
    assert np.array_equal(strategy_forecast(p2), plans["C"])


def test_decisions_up_to_week_t_do_not_depend_on_later_demand(world, fc, plans, demand, delays, cfg):
    k = 5  # demand identical for weeks < k, different afterwards
    d2 = demand.copy()
    rng = np.random.default_rng(3)
    d2[:, :, k:] = rng.poisson(rng.uniform(0, 3, d2[:, :, k:].shape))
    a = simulate(world.public, fc, plans["D"], demand, delays, cfg, record_ledger=False)
    b = simulate(world.public, fc, plans["D"], d2, delays, cfg, record_ledger=False)

    def pick(lst):
        return sorted(x for x in lst if x[0] <= k)

    assert pick(a.ships) == pick(b.ships) and pick(a.orders) == pick(b.orders) and pick(a.transfers) == pick(b.transfers)
    assert not (a.sales[:, :, k:] == b.sales[:, :, k:]).all()  # but later outcomes do differ


def test_simulation_is_reproducible(cfg):
    c = Config.from_dict(cfg.to_dict())
    a = run_seed(5000, c.to_dict(), ["normal"], ["A_equal", "C_forecast", "D_optimized"], want_breakdown=False)
    b = run_seed(5000, c.to_dict(), ["normal"], ["A_equal", "C_forecast", "D_optimized"], want_breakdown=False)
    assert a["rows"] == b["rows"]


def test_policies_share_identical_demand_within_a_seed(cfg):
    out = run_seed(5001, cfg.to_dict(), ["normal"], ["A_equal", "C_forecast"], want_breakdown=False)
    d = {r["policy"]: r["units_demanded"] for r in out["rows"]}
    assert d["A_equal"] == d["C_forecast"]


def test_evaluation_seeds_disjoint_from_development():
    c = Config()
    assert not set(c.sim.eval_seeds) & set(c.sim.dev_seeds)
    assert not set(c.sim.sens_seeds) & (set(c.sim.eval_seeds) | set(c.sim.dev_seeds))
    assert len(c.sim.eval_seeds) >= 30
