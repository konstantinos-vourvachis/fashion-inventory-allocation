"""Data containers. `PublicData` is everything a planner may see; `Truth` is simulator-only."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class PublicData:
    """Planner-visible information. Contains NO latent demand for the planning season."""

    seed: int
    n_weeks: int
    catalog: pd.DataFrame  # one row per SKU (SIMULATED)
    locations: pd.DataFrame  # one row per location (SIMULATED)
    history: pd.DataFrame  # observed (censored) weekly sales of previous seasons (SIMULATED)
    elig: np.ndarray  # [S, L] bool assortment eligibility
    initial_supply: np.ndarray  # [S] int, units bought
    wholesale_res: np.ndarray  # [S] int, committed wholesale units (shipped at t0)
    supplier_avail: np.ndarray  # [S] int, max extra units the supplier can deliver
    price: np.ndarray  # [S] retail price ex VAT
    cost: np.ndarray  # [S] purchase cost
    wholesale_price: np.ndarray  # [S]
    capacity: np.ndarray  # [L] units on hand + inbound
    promo_disc: np.ndarray  # [W, n_styles] known promotional discount
    md_disc: np.ndarray  # [W] known season-end markdown (all styles)
    replen_budget: float  # EUR available for supplier re-orders
    style_of: np.ndarray  # [S]
    colour_of: np.ndarray  # [S] 0 core, 1 seasonal
    size_of: np.ndarray  # [S]
    cat_of: np.ndarray  # [S]
    flags: dict = field(default_factory=lambda: {"data_origin": "SIMULATED"})

    @property
    def S(self) -> int:
        return len(self.price)

    @property
    def L(self) -> int:
        return len(self.capacity)

    @property
    def disc(self) -> np.ndarray:
        """[W, n_styles] effective discount: the larger of promotion and markdown."""
        return np.maximum(self.promo_disc, self.md_disc[:, None])

    def net_price_ws(self) -> np.ndarray:
        """[W, S] net price paid in each week."""
        d = self.disc[:, self.style_of]
        return self.price[None, :] * (1.0 - d)


@dataclass
class Truth:
    """Latent ground truth of the planning season. Only the simulator may read this."""

    mu_sc_loc: np.ndarray  # [n_styles, 2, L] full-price season demand (before size split)
    size_logit_base: np.ndarray  # [L, n_cat, n_sizes] log-share before normalisation
    size_tilt: np.ndarray  # [L, n_cat]
    profile: np.ndarray  # [n_cat, W] weekly profile, mean 1
    elasticity: np.ndarray  # [n_cat]
    alpha: float
    hist_latent_demand: np.ndarray  # [H, W, S, L] latent demand of history seasons (validation only)

    def size_share(self, extra_tilt: float = 0.0) -> np.ndarray:
        from src.config import SIZES

        z = np.linspace(-1, 1, len(SIZES))
        lg = self.size_logit_base[:, :, :] + (self.size_tilt[:, :, None] + extra_tilt) * z[None, None, :]
        e = np.exp(lg - lg.max(-1, keepdims=True))
        return e / e.sum(-1, keepdims=True)

    def mu_week(self, public: PublicData, extra_size_tilt: float = 0.0) -> np.ndarray:
        """[S, L, W] expected weekly latent demand at full price."""
        W = public.n_weeks
        share = self.size_share(extra_size_tilt)  # [L, C, Z]
        sc = public.style_of * 2 + public.colour_of  # [S]
        base = self.mu_sc_loc.reshape(-1, public.L)[sc]  # [S, L]
        sz = share[:, public.cat_of, public.size_of].T  # [S, L]
        prof = self.profile[public.cat_of][:, None, :]  # [S, 1, W]
        return (base * sz)[:, :, None] * prof / W * public.elig[:, :, None]


@dataclass
class World:
    public: PublicData
    truth: Truth
