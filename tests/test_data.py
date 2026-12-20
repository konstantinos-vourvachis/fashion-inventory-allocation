import numpy as np

from src.config import Config
from src.data.generator import generate_world, largest_remainder, realize_demand, seed_seq
from src.data.schema import PublicData


def test_catalogue_dimensions(world):
    p = world.public
    assert p.S == 200 and p.L == 6
    assert p.catalog.style_id.nunique() == 20 and p.catalog.product_id.nunique() == 40
    assert set(p.catalog["size"]) == {"XS", "S", "M", "L", "XL"}
    assert p.initial_supply.sum() == 10_000
    assert (p.wholesale_res <= p.initial_supply).all() and p.wholesale_res.sum() > 0
    assert (p.cost < p.price).all() and (p.wholesale_price > p.cost).all()
    assert (p.catalog.data_origin == "SIMULATED").all() and (p.history.data_origin == "SIMULATED").all()


def test_seed_reproducible_and_distinct():
    a, b, c = generate_world(7, Config()), generate_world(7, Config()), generate_world(8, Config())
    assert np.array_equal(a.public.initial_supply, b.public.initial_supply)
    assert a.public.history.equals(b.public.history)
    assert not np.array_equal(a.public.initial_supply, c.public.initial_supply)
    d1 = realize_demand(a.truth, a.public, seed_seq(7, 10))
    d2 = realize_demand(b.truth, b.public, seed_seq(7, 10))
    assert np.array_equal(d1, d2)


def test_observed_sales_are_censored_by_stock_and_separate_from_latent(world):
    h = world.public.history
    assert (h.units_sold <= h.on_hand_start).all() and (h.units_sold >= 0).all()
    lat = world.truth.hist_latent_demand  # latent lives only in Truth
    assert lat.sum() >= h.units_sold.sum()  # observed (censored) sales never exceed latent demand
    assert not hasattr(world.public, "truth") and not hasattr(world.public, "hist_latent_demand")


def test_public_data_has_no_latent_fields():
    names = set(PublicData.__dataclass_fields__)
    assert not any("latent" in n or "truth" in n or "true" in n for n in names)


def test_largest_remainder_sums_exactly():
    rng = np.random.default_rng(0)
    for _ in range(50):
        w = rng.random(6)
        t = int(rng.integers(0, 300))
        out = largest_remainder(t, w)
        assert out.sum() == t and (out >= 0).all()


def test_zero_demand_world(world, cfg, fc, plans, delays):
    from src.simulation.engine import simulate

    z = np.zeros((200, 6, 12), int)
    r = simulate(world.public, fc, plans["C"], z, delays, cfg)
    assert r.sales.sum() == 0 and r.lost.sum() == 0
    from src.evaluation.metrics import compute_metrics

    m = compute_metrics(world.public, r, cfg)
    assert m["units_sold_dtc"] == 0 and m["fill_rate"] == 0.0 and np.isfinite(m["weeks_of_supply"])
    assert m["replenishment_units_ordered"] == 0 or m["replenishment_units_ordered"] >= 0
