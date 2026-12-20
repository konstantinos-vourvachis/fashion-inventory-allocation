import numpy as np
import pandas as pd

from src.evaluation.metrics import compute_metrics, net_identity_gap
from src.simulation.engine import simulate


def test_no_negative_inventory_and_integers(sim_D):
    assert (sim_D.onhand_end >= 0).all() and (sim_D.dc_end >= 0).all()
    assert (sim_D.sales >= 0).all() and (sim_D.lost >= 0).all()
    assert np.issubdtype(sim_D.sales.dtype, np.integer)
    assert (sim_D.sales + sim_D.lost == sim_D.demand).all()
    assert (sim_D.sales <= sim_D.demand).all()


def test_inventory_conservation(world, sim_D):
    pub = world.public
    # per SKU: initial + ordered == wholesale + sold + leftover (physical + in transit)
    lhs = pub.initial_supply + sim_D.ordered_units
    rhs = pub.wholesale_res + sim_D.sales.sum((1, 2)) + sim_D.leftover_units_s
    assert (lhs == rhs).all()
    # and via the ledger: every unit receipt/shipment is accounted for
    led = pd.DataFrame(sim_D.ledger, columns=["week", "sku", "loc", "type", "qty"])
    assert led[led.type == "supplier_order"].qty.sum() == sim_D.ordered_units.sum()
    assert led[led.type == "sale"].qty.sum() == sim_D.sales.sum()
    assert led[led.type == "initial_allocation"].qty.sum() == sim_D.X0.sum()


def test_weekly_stock_balance(world, sim_D):
    """End-of-week network stock = opening - sales + supplier receipts (transit between nodes nets out)."""
    pub = world.public
    W = pub.n_weeks
    total_end = sim_D.onhand_end.sum((0, 1)) + sim_D.dc_end.sum(0)
    led = pd.DataFrame(sim_D.ledger, columns=["week", "sku", "loc", "type", "qty"])
    recv = led[led.type == "receipt_supplier"].groupby("week").qty.sum().reindex(range(1, W + 1), fill_value=0).to_numpy()
    sold = sim_D.sales.sum((0, 1))
    shipped = led[led.type == "ship_dc_to_location"].groupby("week").qty.sum().reindex(range(1, W + 1), fill_value=0).to_numpy()
    recv_loc = led[led.type == "receipt_location"].groupby("week").qty.sum().reindex(range(1, W + 1), fill_value=0).to_numpy()
    opening = (pub.initial_supply - pub.wholesale_res).sum()
    # on-hand + DC + in-flight(loc) + (nothing else) ; in-flight = cumulative shipped(+transfers out) - cumulative received at loc
    tr_out = led[led.type == "transfer_out"].groupby("week").qty.sum().reindex(range(1, W + 1), fill_value=0).to_numpy()
    inflight = np.cumsum(shipped + tr_out - recv_loc)
    expected = opening + np.cumsum(recv) - np.cumsum(sold) - inflight
    assert (total_end == expected).all()


def test_replenishment_arrives_only_after_lead_time(world, cfg, sim_D):
    L = cfg.rep.supplier_lead_weeks
    assert len(sim_D.orders) > 0
    for wk, s, q, arr_plan, arr_act, cost in sim_D.orders:
        assert arr_plan == wk + L and arr_act >= wk + L  # never before the nominal lead time
    ship_lead = np.array([cfg.rep.ship_lead_store] * 5 + [cfg.rep.ship_lead_online])
    for wk, s, l, q, arr in sim_D.ships:
        assert arr == wk + ship_lead[l]
    led = pd.DataFrame(sim_D.ledger, columns=["week", "sku", "loc", "type", "qty"])
    first_recv = led[led.type == "receipt_supplier"].week.min()
    first_order = led[led.type == "supplier_order"].week.min()
    assert first_recv >= first_order + L


def test_extended_lead_time_delays_receipts(world, fc, plans, demand, delays, cfg):
    a = simulate(world.public, fc, plans["C"], demand, delays, cfg, lead_shift=0, record_ledger=True)
    b = simulate(world.public, fc, plans["C"], demand, delays, cfg, lead_shift=2, record_ledger=True)
    assert len(a.orders) > 0
    assert min(o[4] - o[0] for o in b.orders) >= cfg.rep.supplier_lead_weeks + 2
    assert b.received_sup.sum() <= a.received_sup.sum()


def test_store_capacity_respected_weekly(world, sim_D):
    assert (sim_D.onhand_end.sum(0) <= world.public.capacity[:, None] + 1e-9).all()


def test_replenishment_budget_and_supplier_availability(world, sim_D):
    pub = world.public
    spent = float((sim_D.ordered_units * pub.cost).sum())
    assert spent <= pub.replen_budget + 1e-6
    assert (sim_D.ordered_units <= pub.supplier_avail).all()


def test_wholesale_reservation_shipped_in_full(world, sim_D):
    led = pd.DataFrame(sim_D.ledger, columns=["week", "sku", "loc", "type", "qty"])
    w = led[led.type == "wholesale_shipment"].groupby("sku").qty.sum().reindex(range(world.public.S), fill_value=0)
    assert (w.to_numpy() == world.public.wholesale_res).all()


def test_financial_identity_and_independent_recomputation(world, sim_D, cfg):
    pub, e = world.public, cfg.econ
    m = compute_metrics(pub, sim_D, cfg)
    assert abs(net_identity_gap(m)) < 1e-6
    # independent loop-based recomputation of revenue and holding cost on a sample of cells
    pn = pub.net_price_ws()
    rev = 0.0
    for s in range(pub.S):
        for l in range(pub.L):
            for t in range(pub.n_weeks):
                rev += sim_D.sales[s, l, t] * pn[t, s]
    assert abs(rev - m["revenue_dtc"]) < 1e-6
    hold = 0.0
    for t in range(pub.n_weeks):
        hold += e.holding_rate_weekly * ((sim_D.onhand_end[:, :, t].sum(1) + sim_D.dc_end[:, t]) * pub.cost).sum()
    assert abs(hold - m["holding_cost"]) < 1e-6
    assert abs(m["fill_rate"] - sim_D.sales.sum() / sim_D.demand.sum()) < 1e-12
    assert abs(m["revenue_wholesale"] - (pub.wholesale_res * pub.wholesale_price).sum()) < 1e-6
    assert 0 <= m["stockout_rate"] <= 1 and 0 <= m["sell_through_dtc"] <= 1.0001 and 0 <= m["allocation_efficiency"] <= 1


def test_hand_checkable_tiny_case(world, fc, cfg):
    """One SKU in one store, constant demand: revenue / lost sales / holding cost are computable by hand."""
    pub = world.public
    S, L, W = pub.S, pub.L, 12
    X = np.zeros((S, L), int)
    X[0, 0] = 10
    pub2 = type(pub)(
        **{
            **pub.__dict__,
            "initial_supply": np.where(np.arange(S) == 0, 10, 0),
            "wholesale_res": np.zeros(S, int),
            "supplier_avail": np.zeros(S, int),
            "promo_disc": np.zeros_like(pub.promo_disc),
            "md_disc": np.zeros(W),
        }
    )
    D = np.zeros((S, L, W), int)
    D[0, 0, :] = 2  # 2 units / week for 12 weeks vs 10 in stock
    import copy

    c2 = copy.deepcopy(cfg)
    c2.rep.enable_transfers = False  # isolate the arithmetic from the transfer rule
    r = simulate(pub2, fc, X, D, np.zeros((W, S), int), c2)
    assert r.sales[0, 0].sum() == 10 and r.lost[0, 0].sum() == 14
    m = compute_metrics(pub2, r, cfg)
    p, c = pub.price[0], pub.cost[0]
    assert abs(m["revenue_dtc"] - 10 * p) < 1e-9
    assert abs(m["lost_sales_value"] - 14 * p) < 1e-9
    assert abs(m["goodwill_cost"] - cfg.econ.goodwill_rate * 14 * p) < 1e-9
    # stock after weeks 1..5 = 8,6,4,2,0
    assert abs(m["holding_cost"] - cfg.econ.holding_rate_weekly * c * (8 + 6 + 4 + 2)) < 1e-9
    assert m["ending_inventory_units"] == 0 and abs(m["fill_rate"] - 10 / 24) < 1e-12
