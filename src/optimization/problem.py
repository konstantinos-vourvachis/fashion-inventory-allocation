"""Allocation problem definition shared by ALL strategies (same budget, same commercial restrictions)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.analytics.forecast import Forecast
from src.config import ONLINE, Config
from src.data.schema import PublicData


class InfeasibleAllocationError(Exception):
    """Raised when the commercial restrictions cannot be satisfied simultaneously."""

    def __init__(self, reasons):
        self.reasons = [reasons] if isinstance(reasons, str) else list(reasons)
        super().__init__("Infeasible allocation problem: " + "; ".join(self.reasons))


@dataclass
class AllocationProblem:
    public: PublicData
    fc: Forecast
    cfg: Config
    A: np.ndarray  # [S] non-wholesale stock available
    U: np.ndarray  # [S] max units that may leave the DC at t0 (reserve kept in DC)
    elig: np.ndarray  # [S, L]
    cap: np.ndarray  # [L]
    mu_early: np.ndarray  # [S, L] forecast demand over the early (unrecoverable) weeks
    mu_H: np.ndarray  # [S, L] forecast demand over the overage horizon (season)
    cu: np.ndarray  # [S] underage cost per unit
    co: np.ndarray  # [S] overage cost per unit
    horizon: int

    @property
    def S(self):
        return len(self.A)

    @property
    def L(self):
        return self.elig.shape[1]

    def groups(self, mandatory_only: bool = False):
        """Yield (style-colour, store j, SKU indices over sizes) for store display groups.
        Display rules (min units / min sizes) apply to a group only if the store carries it; mandatory
        groups (brand-presence stores) must be carried."""
        Z = 5
        for sc in range(self.S // Z):
            ids = np.arange(sc * Z, (sc + 1) * Z)
            for j in range(self.L):
                if j != ONLINE and self.elig[ids[0], j] and (not mandatory_only or self.is_mandatory(j, ids)):
                    yield sc, j, ids

    def is_mandatory(self, j: int, ids: np.ndarray) -> bool:
        """Brand-presence stores must carry every style-colour, unless the pushable stock cannot cover a minimum
        display (rule: the obligation is waived for style-colours below the display minimum)."""
        o = self.cfg.opt
        return (
            j in o.mandatory_stores
            and self.U[ids].sum() >= o.display_min_units
            and (self.U[ids] >= 1).sum() >= o.display_min_sizes
        )


def build_problem(public: PublicData, fc: Forecast, cfg: Config) -> AllocationProblem:
    o, e = cfg.opt, cfg.econ
    A = public.initial_supply - public.wholesale_res
    rho = o.dc_reserve_frac + np.where(public.supplier_avail <= 0, o.dc_reserve_extra_no_resupply, 0.0)
    U = np.maximum(A - np.ceil(rho * A).astype(int), 0)
    H, H1 = o.alloc_horizon_weeks, o.alloc_early_weeks
    mu_H = fc.mu[:, :, :H].sum(2)
    mu_early = fc.mu[:, :, :H1].sum(2)
    pnet = public.price * (1 - public.disc[:H1][:, public.style_of].mean(0))
    margin = pnet - public.cost
    cu = margin + e.goodwill_rate * pnet  # unrecoverable early lost sale: margin + goodwill
    co = (
        (1 - e.salvage_rate_of_cost) * public.cost  # unit unsold at season end: write-down ...
        + e.holding_rate_weekly * public.cost * H / 2  # ... plus average holding ...
        + o.strand_prob_markdown * e.markdown_pct * public.price
    )  # ... plus markdown exposure
    return AllocationProblem(public, fc, cfg, A, U, public.elig.copy(), public.capacity.copy(), mu_early, mu_H, cu, co, H)


def check_feasibility(p: AllocationProblem) -> list[str]:
    """Necessary conditions. Returns a list of human-readable reasons (empty list => no violation detected)."""
    r, o, pub = [], p.cfg.opt, p.public
    bad = np.where(pub.wholesale_res > pub.initial_supply)[0]
    if len(bad):
        r.append(f"wholesale reservation exceeds supply for {len(bad)} SKUs (first: {pub.catalog.sku_id[bad[0]]})")
    need_store = np.zeros(p.L)
    for sc, j, ids in p.groups(mandatory_only=True):
        need_store[j] += o.display_min_units
        n_st = len(o.mandatory_stores)
        if p.U[ids].sum() < n_st * o.display_min_units:
            r.append(
                f"mandatory display of {pub.catalog.product_id[ids[0]]}: {n_st}x{o.display_min_units}"
                f" units > pushable units {int(p.U[ids].sum())}"
            )
        if np.minimum(p.U[ids], n_st).sum() < n_st * o.display_min_sizes:
            r.append(
                f"mandatory display of {pub.catalog.product_id[ids[0]]}: cannot show {o.display_min_sizes} sizes in {n_st} stores"
            )
    for j in range(p.L):
        if need_store[j] > p.cap[j]:
            r.append(f"location {pub.locations.loc_id[j]}: display minimum {int(need_store[j])} > capacity {int(p.cap[j])}")
    return list(dict.fromkeys(r))[:20]


def validate_plan(p: AllocationProblem, X: np.ndarray, tol=0) -> list[str]:
    """Return a list of constraint violations of integer plan X[S, L] (empty list => valid)."""
    v, o, pub = [], p.cfg.opt, p.public
    if X.shape != (p.S, p.L) or not np.issubdtype(X.dtype, np.integer):
        v.append("plan must be an integer array [S, L]")
        return v
    if (X < 0).any():
        v.append("negative allocation")
    if (X[~p.elig] != 0).any():
        v.append("allocation to ineligible store-style")
    if (X.sum(1) > p.U).any():
        v.append("allocation exceeds pushable stock (SKU level)")
    if (X.sum(1) + pub.wholesale_res > pub.initial_supply).any():
        v.append("allocation + wholesale exceeds initial supply")
    if (
        pub.initial_supply - pub.wholesale_res - X.sum(1) < np.ceil((pub.initial_supply - pub.wholesale_res) * o.dc_reserve_frac)
    ).any() and (X.sum(1) > p.U).any():
        v.append("warehouse reserve violated")
    if (X.sum(0) > p.cap + tol).any():
        v.append("store capacity exceeded")
    tot = X.sum()
    if tot > 0 and X[:, ONLINE].sum() + 1e-9 < o.online_min_share * tot - 1:
        v.append("online minimum share violated")
    for sc, j, ids in p.groups():
        x = X[ids, j]
        if x.sum() == 0 and not p.is_mandatory(j, ids):
            continue  # optional group not carried
        if x.sum() < o.display_min_units:
            v.append(f"display minimum units violated at {pub.locations.loc_id[j]} {pub.catalog.product_id[ids[0]]}")
        if (x >= 1).sum() < o.display_min_sizes:
            v.append(f"display minimum sizes violated at {pub.locations.loc_id[j]} {pub.catalog.product_id[ids[0]]}")
        if len(v) > 10:
            break
    return v
