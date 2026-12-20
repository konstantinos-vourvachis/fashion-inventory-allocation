"""Evaluation scenarios. Planning-visible changes (inventory, markdown calendar) vs. unforeseen shocks (demand, lead time, promo, sizes)."""

from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np

from src.config import Config
from src.data.schema import PublicData


@dataclass(frozen=True)
class Scenario:
    name: str
    description: str
    demand_mult: float = 1.0  # unforeseen demand level shock
    lead_shift: int = 0  # unforeseen extra supplier weeks (planner assumes nominal lead time)
    unplanned_promo: tuple | None = None  # (first_week, last_week, discount) NOT in the planner's calendar
    size_tilt: float = 0.0  # unforeseen shift of true size demand towards larger sizes
    markdown: tuple | None = None  # (start_week, pct): known markdown calendar override
    inventory_scale: float = 1.0  # known: supply shortfall factor on the initial buy
    supplier_scale: float = 1.0

    @property
    def plan_key(self) -> str:
        return f"md{self.markdown}-inv{self.inventory_scale}-sup{self.supplier_scale}"


SCENARIOS = [
    Scenario("normal", "Baseline demand as forecast"),
    Scenario("demand_up_20", "Unforeseen +20% demand", demand_mult=1.2),
    Scenario("demand_down_20", "Unforeseen -20% demand", demand_mult=0.8),
    Scenario("extended_lead_time", "Supplier lead time +2 weeks vs plan", lead_shift=2),
    Scenario("sudden_promotion", "Unplanned 25% promotion in weeks 4-5", unplanned_promo=(4, 5, 0.25)),
    Scenario("incorrect_size_assumption", "True size demand shifts to larger sizes (+0.5 logit tilt)", size_tilt=0.5),
    Scenario("end_of_season_markdown", "Deep, early markdown: 40% from week 8 (known to planner)", markdown=(8, 0.40)),
    Scenario(
        "limited_inventory",
        "Supply shortfall: 70% of buy delivered, supplier availability halved",
        inventory_scale=0.70,
        supplier_scale=0.5,
    ),
]
SCEN_BY_NAME = {s.name: s for s in SCENARIOS}


def apply_planning_changes(public: PublicData, scen: Scenario, cfg: Config) -> PublicData:
    """Return the planner-visible data after applying publicly KNOWN scenario changes."""
    p = copy.copy(public)
    if scen.markdown is not None:
        wk, pct = scen.markdown
        md = np.zeros(public.n_weeks)
        md[wk - 1 :] = pct
        p.md_disc = md
    if scen.inventory_scale != 1.0:
        new = np.maximum(public.wholesale_res, np.round(public.initial_supply * scen.inventory_scale).astype(int))
        p.initial_supply = new
        p.supplier_avail = np.round(public.supplier_avail * scen.supplier_scale).astype(int)
        p.replen_budget = float(public.replen_budget * scen.inventory_scale)
    return p


def unplanned_discount(scen: Scenario, public: PublicData) -> np.ndarray | None:
    if scen.unplanned_promo is None:
        return None
    a, b, pct = scen.unplanned_promo
    d = np.zeros_like(public.promo_disc)
    d[a - 1 : b, :] = pct
    return d
