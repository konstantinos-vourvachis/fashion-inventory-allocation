import pytest

from src.analytics.forecast import fit_forecast
from src.config import Config
from src.data.generator import generate_world, realize_demand, seed_seq
from src.optimization.problem import build_problem


@pytest.fixture(scope="session")
def cfg():
    c = Config()
    c.opt.milp_time_limit_s = 30
    return c


@pytest.fixture(scope="session")
def world(cfg):
    return generate_world(42, cfg)


@pytest.fixture(scope="session")
def fc(world, cfg):
    return fit_forecast(world.public, cfg)


@pytest.fixture(scope="session")
def prob(world, fc, cfg):
    return build_problem(world.public, fc, cfg)


@pytest.fixture(scope="session")
def demand(world, cfg):
    return realize_demand(world.truth, world.public, seed_seq(42, 10))


@pytest.fixture(scope="session")
def delays(world, cfg):
    return (seed_seq(42, 11).random((12, world.public.S)) < cfg.rep.delay_prob).astype(int)


@pytest.fixture(scope="session")
def plans(prob):
    from src.optimization.milp import strategy_optimized
    from src.optimization.strategies import strategy_equal, strategy_forecast, strategy_history

    P = {"A": strategy_equal(prob), "B": strategy_history(prob), "C": strategy_forecast(prob)}
    P["D"], _ = strategy_optimized(prob, hint=P["C"])
    return P


@pytest.fixture(scope="session")
def sim_D(world, fc, plans, demand, delays, cfg):
    from src.simulation.engine import simulate

    return simulate(world.public, fc, plans["D"], demand, delays, cfg, record_ledger=True)
