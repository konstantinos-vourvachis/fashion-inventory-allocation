"""Central, hashable configuration. Every economic assumption lives here (see README)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path

import yaml

CATEGORIES = ["Outerwear", "Knitwear", "Dresses", "Tops", "Trousers"]
SIZES = ["XS", "S", "M", "L", "XL"]
LOC_IDS = ["S01", "S02", "S03", "S04", "S05", "ONL"]
LOC_NAMES = ["Milan flagship", "Paris", "Berlin", "Madrid", "Amsterdam", "Online"]
ONLINE = 5


@dataclass
class DataCfg:
    n_styles: int = 20
    total_units: int = 10_000
    n_weeks: int = 12
    n_history_seasons: int = 3
    demand_supply_ratio: float = 0.92  # expected DTC demand / DTC supply (normal scenario)
    wholesale_share_lo: float = 0.04  # per style-colour wholesale reservation share of supply
    wholesale_share_hi: float = 0.18
    wholesale_price_ratio: float = 0.50  # wholesale price / retail price (ex VAT)
    cost_ratio_lo: float = 0.30  # purchase cost / retail price
    cost_ratio_hi: float = 0.38
    store_capacity: tuple = (1100, 900, 750, 650, 600, 2600)  # units on hand + inbound, per location
    traffic_share: tuple = (0.20, 0.16, 0.13, 0.11, 0.10, 0.30)
    store_carry_prob: float = 0.75
    buy_noise_sigma: float = 0.30  # merchants' buy-plan error vs. true demand
    persistence_rho: float = 0.60  # season-to-season persistence of latent popularity
    style_sigma: float = 0.55
    store_style_sigma: float = 0.25
    alpha_true: float = 0.20  # NB over-dispersion of weekly demand (var = m + alpha m^2)
    supplier_zero_prob: float = 0.15  # share of SKUs the supplier cannot re-supply
    supplier_avail_lo: float = 0.15
    supplier_avail_hi: float = 0.45
    elasticity_true: tuple = (1.3, 1.6, 1.9, 2.2, 1.5)  # per category
    promo_week_start: int = 7  # known promotion weeks (1-indexed, inclusive)
    promo_week_end: int = 8
    promo_pct: float = 0.15
    n_promo_styles: int = 6


@dataclass
class EconCfg:
    holding_rate_weekly: float = 0.006  # of unit cost per unit-week on hand (stores + DC)
    goodwill_rate: float = 0.15  # lost-sales goodwill cost, share of net price per lost unit
    salvage_rate_of_cost: float = 0.45  # end-of-season liquidation value, share of unit cost
    ship_cost_store: float = 0.90  # EUR/unit DC -> store
    ship_cost_online: float = 0.50  # EUR/unit DC -> online fulfilment stock
    transfer_cost: float = 1.60  # EUR/unit store <-> store transfer
    markdown_start_week: int = 10  # 1-indexed
    markdown_pct: float = 0.20
    planner_elasticity: float = 1.5  # planner's (uniform) assumed price elasticity


@dataclass
class OptCfg:
    dc_reserve_frac: float = 0.40  # share of non-wholesale stock that must remain in DC at t0
    dc_reserve_extra_no_resupply: float = 0.10
    alloc_early_weeks: int = 3  # weeks before the first replenishment can land: lost sales are unrecoverable
    alloc_horizon_weeks: int = 12  # overage is judged against demand over this horizon (full season)
    display_min_units: int = 4  # per store x style-colour (sum over sizes)
    display_min_sizes: int = 3  # distinct sizes with >=1 unit per store x style-colour
    mandatory_stores: tuple = (0,)  # stores that must carry every style-colour (brand presence)
    online_min_share: float = 0.20  # of allocated units
    imbalance_lambda: float = 0.25  # EUR per unit of deviation from forecast location share
    late_underage_share: float = 0.15  # phi: share of post-early demand that replenishment fails to rescue
    strand_prob_markdown: float = 0.40  # P(surplus unit is eventually sold at markdown)
    forecast_bias: float = 1.0  # planner level bias (sensitivity only)
    size_curve_mode: str = "local_smoothed"  # global | local_raw | local_smoothed
    force_full_push: bool = True  # D pushes exactly the pushable stock U (placement-only); False = free push ablation
    milp_time_limit_s: float = 45.0
    milp_rel_gap: float = 1e-6
    milp_threads: int = 1


@dataclass
class RepCfg:
    supplier_lead_weeks: int = 3
    delay_prob: float = 0.15  # extra 1-week supplier delay per order (not known to planner)
    ship_lead_store: int = 2
    ship_lead_online: int = 1
    transfer_lead: int = 1
    budget_frac: float = 0.12  # replenishment budget as share of initial buy value
    cr_lo: float = 0.55
    cr_hi: float = 0.97
    strand_prob_end: float = 0.15
    posterior_prior_units: float = 6.0
    enable_transfers: bool = True


@dataclass
class SimCfg:
    dev_seeds: tuple = tuple(range(1000, 1010))
    eval_seeds: tuple = tuple(range(5000, 5030))
    sens_seeds: tuple = tuple(range(7000, 7008))
    demo_seed: int = 42
    n_workers: int = 4


@dataclass
class Config:
    data: DataCfg = field(default_factory=DataCfg)
    econ: EconCfg = field(default_factory=EconCfg)
    opt: OptCfg = field(default_factory=OptCfg)
    rep: RepCfg = field(default_factory=RepCfg)
    sim: SimCfg = field(default_factory=SimCfg)

    def to_dict(self) -> dict:
        return json.loads(json.dumps(asdict(self)))

    @classmethod
    def from_dict(cls, d: dict) -> "Config":
        return _fill(cls(), d)

    def hash(self) -> str:
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True).encode()).hexdigest()[:12]


def _fill(dc, d: dict):
    for f in fields(dc):
        if f.name in d:
            v = d[f.name]
            cur = getattr(dc, f.name)
            if is_dataclass(cur):
                _fill(cur, v)
            else:
                setattr(dc, f.name, tuple(v) if isinstance(cur, tuple) else v)
    return dc


def load_config(path: str | Path | None = None, overrides: dict | None = None) -> Config:
    cfg = Config()
    if path:
        _fill(cfg, yaml.safe_load(Path(path).read_text()) or {})
    if overrides:
        _fill(cfg, overrides)
    return cfg
