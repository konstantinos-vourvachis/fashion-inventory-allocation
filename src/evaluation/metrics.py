"""Business metrics. Every definition is documented in README ("Metric definitions") and tested.

Notation (per simulation run): D = latent DTC demand, Q = units sold DTC, Lo = lost units, p_t = net price in week t,
c = unit cost, h = weekly holding rate, g = goodwill rate, s = salvage rate of cost, W = 12 weeks.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import LOC_IDS, Config
from src.data.schema import PublicData
from src.simulation.engine import SimResult


def compute_metrics(public: PublicData, r: SimResult, cfg: Config, horizon: int | None = None) -> dict:
    e = cfg.econ
    W = public.n_weeks
    H = horizon or cfg.opt.alloc_horizon_weeks
    pn = public.net_price_ws()  # [W, S]
    sales_s = r.sales.sum(1)  # [S, W]
    lost_s = r.lost.sum(1)
    revenue_dtc = float((sales_s * pn.T).sum())
    wholesale_rev = float((public.wholesale_res * public.wholesale_price).sum())
    units_sold = int(r.sales.sum())
    units_dem = int(r.demand.sum())
    lost_units = int(r.lost.sum())
    lost_value = float((lost_s * pn.T).sum())
    cogs_dtc = float((r.sales.sum((1, 2)) * public.cost).sum())
    cogs_ws = float((public.wholesale_res * public.cost).sum())
    gross_margin = revenue_dtc + wholesale_rev - cogs_dtc - cogs_ws
    gm_dtc, gm_ws = revenue_dtc - cogs_dtc, wholesale_rev - cogs_ws
    initial_cost = float((public.initial_supply * public.cost).sum())
    replen_cost = float((r.ordered_units * public.cost).sum())
    purchase_cost = initial_cost + replen_cost
    on_units_w = r.onhand_end.sum((0, 1)) + r.dc_end.sum(0)  # [W] end-of-week units, stores+online+DC
    on_val_w = (r.onhand_end.sum(1) * public.cost[:, None]).sum(0) + (r.dc_end * public.cost[:, None]).sum(0)
    holding_cost = float(e.holding_rate_weekly * on_val_w.sum())
    ship_units_store = float(r.X0[:, :5].sum() + r.replen_shipped_units[:, :5].sum())
    ship_units_online = float(r.X0[:, 5].sum() + r.replen_shipped_units[:, 5].sum())
    ship_cost = ship_units_store * e.ship_cost_store + ship_units_online * e.ship_cost_online + r.transfer_units * e.transfer_cost
    goodwill_cost = float(e.goodwill_rate * (lost_s * pn.T).sum())
    leftover_units = int(r.leftover_units_s.sum())
    leftover_value_cost = float((r.leftover_units_s * public.cost).sum())
    salvage_value = e.salvage_rate_of_cost * leftover_value_cost
    excess_stock_cost = (1 - e.salvage_rate_of_cost) * leftover_value_cost
    net = revenue_dtc + wholesale_rev + salvage_value - purchase_cost - holding_cost - ship_cost - goodwill_cost
    md = public.md_disc[:, None][:, 0][:, None] * np.ones((1, public.S))  # [W, S]
    promo_part = np.maximum(public.disc[:, public.style_of] - md, 0)
    markdown_cost = float((sales_s * (public.price[None, :] * md).T).sum())
    promo_cost = float((sales_s * (public.price[None, :] * promo_part).T).sum())
    dtc_supply = float(public.initial_supply.sum() - public.wholesale_res.sum() + r.received_sup.sum())
    D_H = r.demand[:, :, :H].sum(2)
    alloc_eff = float(np.minimum(r.X0, D_H).sum() / max(r.X0.sum(), 1))
    coverage = float(np.minimum(r.X0, D_H).sum() / max(D_H.sum(), 1))
    cells = r.demand > 0
    stockout_rate = float(((r.lost > 0) & cells).sum() / max(cells.sum(), 1))
    avg_inv_units = float(on_units_w.mean())
    avg_inv_val = float(on_val_w.mean())
    weekly_sales = units_sold / W
    return {
        "revenue_dtc": revenue_dtc,
        "revenue_wholesale": wholesale_rev,
        "revenue_total": revenue_dtc + wholesale_rev,
        "units_demanded": units_dem,
        "units_sold_dtc": units_sold,
        "lost_sales_units": lost_units,
        "lost_sales_value": lost_value,
        "lost_margin": float((lost_s * (pn.T - public.cost[:, None])).sum()),
        "fill_rate": units_sold / max(units_dem, 1),
        "stockout_rate": stockout_rate,
        "sell_through_dtc": units_sold / max(dtc_supply, 1),
        "sell_through_total": (units_sold + int(public.wholesale_res.sum()))
        / max(public.initial_supply.sum() + r.received_sup.sum(), 1),
        "inventory_turnover": cogs_dtc / max(avg_inv_val, 1e-9),
        "weeks_of_supply": avg_inv_units / max(weekly_sales, 1e-9),
        "avg_inventory_units": avg_inv_units,
        "avg_inventory_value": avg_inv_val,
        "ending_inventory_units": leftover_units,
        "ending_inventory_value_cost": leftover_value_cost,
        "holding_cost": holding_cost,
        "markdown_cost": markdown_cost,
        "promo_discount_cost": promo_cost,
        "excess_stock_cost": excess_stock_cost,
        "shipping_transfer_cost": ship_cost,
        "goodwill_cost": goodwill_cost,
        "purchase_cost": purchase_cost,
        "replenishment_purchase_cost": replen_cost,
        "salvage_value": salvage_value,
        "gross_margin": gross_margin,
        "gross_margin_dtc": gm_dtc,
        "gross_margin_wholesale": gm_ws,
        "wholesale_units": int(public.wholesale_res.sum()),
        "net_contribution": net,
        "net_contribution_ex_goodwill": net + goodwill_cost,
        "allocation_efficiency": alloc_eff,
        "demand_coverage_horizon": coverage,
        "initial_push_units": int(r.X0.sum()),
        "dc_units_after_push": int(public.initial_supply.sum() - public.wholesale_res.sum() - r.X0.sum()),
        "replenishment_units_ordered": int(r.ordered_units.sum()),
        "replenishment_units_received": int(r.received_sup.sum()),
        "transfer_units": int(r.transfer_units),
        "n_orders": len(r.orders),
    }


def net_identity_gap(m: dict) -> float:
    """net = gross margin - excess stock cost - holding - shipping/transfer - goodwill (must be ~0 gap)."""
    rhs = m["gross_margin"] - m["excess_stock_cost"] - m["holding_cost"] - m["shipping_transfer_cost"] - m["goodwill_cost"]
    return m["net_contribution"] - rhs


def cell_frame(public: PublicData, r: SimResult, cfg: Config) -> pd.DataFrame:
    """Per SKU x location outcomes for dimension breakdowns."""
    pn = public.net_price_ws()
    S, L, W = r.sales.shape
    rev = (r.sales * pn.T[:, None, :]).sum(2)
    lostv = (r.lost * pn.T[:, None, :]).sum(2)
    ss, ll = np.meshgrid(np.arange(S), np.arange(L), indexing="ij")
    df = pd.DataFrame(
        {
            "sku": ss.ravel(),
            "loc": ll.ravel(),
            "demand": r.demand.sum(2).ravel(),
            "sold": r.sales.sum(2).ravel(),
            "lost": r.lost.sum(2).ravel(),
            "revenue": rev.ravel(),
            "lost_value": lostv.ravel(),
            "avg_inventory": r.onhand_end.mean(2).ravel(),
            "end_inventory": r.onhand_end[:, :, -1].ravel(),
            "initial_alloc": r.X0.ravel(),
        }
    )
    return df[public.elig.ravel()]


def breakdowns(public: PublicData, r: SimResult, cfg: Config) -> pd.DataFrame:
    df = cell_frame(public, r, cfg)
    cat = public.catalog
    df["store"] = np.array(LOC_IDS)[df["loc"]]
    df["channel"] = np.where(df["loc"] == 5, "online", "store")
    df["product"] = cat.product_id.to_numpy()[df.sku]
    df["style"] = cat.style_id.to_numpy()[df.sku]
    df["size"] = cat["size"].to_numpy()[df.sku]
    df["colour_type"] = cat.colour_type.to_numpy()[df.sku]
    df["category"] = cat.category.to_numpy()[df.sku]
    out = []
    for dim in ["store", "product", "style", "size", "colour_type", "channel", "category"]:
        g = df.groupby(dim)[
            ["demand", "sold", "lost", "revenue", "lost_value", "avg_inventory", "end_inventory", "initial_alloc"]
        ].sum()
        g["fill_rate"] = g.sold / g.demand.replace(0, np.nan)
        g["sell_through_initial"] = g.sold / g.initial_alloc.replace(0, np.nan)
        g = g.reset_index().rename(columns={dim: "key"})
        g.insert(0, "dimension", dim)
        out.append(g)
    return pd.concat(out, ignore_index=True)
