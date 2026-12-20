"""Demand forecast built ONLY from planner-visible history (no latent demand of the planning season).

Level: Poisson regression (scikit-learn) of next-season full-price-equivalent demand per style-colour x location
       on last-season uncensored demand and attributes. Size split: hierarchical Dirichlet-smoothed curves.
Shape: smoothed weekly category profile.  Calendar: known promotions/markdowns with the planner's elasticity.
Uncertainty: NB over-dispersion calibrated on a one-season-ahead backtest.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.linear_model import PoissonRegressor
from sklearn.preprocessing import StandardScaler

from src.analytics.curves import demand_estimates, size_curves
from src.config import CATEGORIES, Config
from src.data.schema import PublicData
from src.data.store import connect, run_sql


@dataclass
class Forecast:
    mu: np.ndarray  # [S, L, W] planner's expected weekly demand (incl. known calendar)
    mu_fp_sc_loc: np.ndarray  # [n_styles, 2, L] full-price season demand per style-colour x location
    size_share: np.ndarray  # [L, n_styles, Z] size curve used
    profile: np.ndarray  # [C, W]
    alpha: float  # NB over-dispersion used for safety stocks / newsvendor
    curves: dict = field(default_factory=dict)
    info: dict = field(default_factory=dict)


def _sc_arrays(public: PublicData, de: pd.DataFrame, H: int, season_ids):
    ns, L = int(public.style_of.max()) + 1, public.L
    Y = np.zeros((len(season_ids), ns, 2, L))
    for i, s in enumerate(season_ids):
        d = de[de.season == s]
        np.add.at(
            Y[i],
            (public.style_of[d.sku_idx.to_numpy()], public.colour_of[d.sku_idx.to_numpy()], d.loc_idx.to_numpy()),
            d.demand_est.to_numpy(),
        )
    return Y


def _features(Yprev, public: PublicData):
    ns, _, L = Yprev.shape
    cat_style = np.arange(ns) * len(CATEGORIES) // ns
    price_style = np.array([public.price[public.style_of == s].mean() for s in range(ns)])
    rows, idx = [], []
    for s in range(ns):
        for c in range(2):
            for l in range(L):
                if not public.elig[s * 10, l]:
                    continue
                oh = np.zeros(len(CATEGORIES))
                oh[cat_style[s]] = 1
                lo = np.zeros(L)
                lo[l] = 1
                rows.append(
                    [
                        np.log1p(Yprev[s, c, l]),
                        np.log1p(Yprev[s, :, l].sum()),
                        np.log1p(Yprev[s].sum()),
                        np.log1p(Yprev[:, c, l].sum()),
                        c,
                        np.log(price_style[s]),
                        *oh,
                        *lo,
                    ]
                )
                idx.append((s, c, l))
    return np.array(rows), idx


def _fit_level(public, Y, season_pairs):
    """Fit on (features from season i -> target season i+1) pairs; return model + scaler."""
    Xs, ys = [], []
    for i in season_pairs:
        X, idx = _features(Y[i], public)
        Xs.append(X)
        ys.append(np.array([Y[i + 1][s, c, l] for s, c, l in idx]))
    X, y = np.vstack(Xs), np.concatenate(ys)
    sc = StandardScaler().fit(X)
    m = PoissonRegressor(alpha=1e-2, max_iter=2000).fit(sc.transform(X), y)
    return m, sc


def fit_forecast(public: PublicData, cfg: Config, size_mode: str | None = None, bias: float | None = None) -> Forecast:
    size_mode = size_mode or cfg.opt.size_curve_mode
    bias = cfg.opt.forecast_bias if bias is None else bias
    e_hat = cfg.econ.planner_elasticity
    W, ns, L = public.n_weeks, int(public.style_of.max()) + 1, public.L
    con = connect(public)
    de = demand_estimates(public, e_hat, con)
    seasons = sorted(de.season.unique())
    Y = _sc_arrays(public, de, len(seasons), seasons)  # [H, ns, 2, L]
    H = len(seasons)
    # --- backtest (train on all but last transition) -> calibrate dispersion
    m_bt, sc_bt = _fit_level(public, Y, list(range(H - 2)))
    Xb, idxb = _features(Y[H - 2], public)
    mu_b = m_bt.predict(sc_bt.transform(Xb))
    yb = np.array([Y[H - 1][s, c, l] for s, c, l in idxb])
    mask = mu_b > 1.0
    alpha_hat = float(np.clip(((yb[mask] - mu_b[mask]) ** 2 - mu_b[mask]).sum() / (mu_b[mask] ** 2).sum(), 0.05, 1.5))
    wape = float(np.abs(yb - mu_b).sum() / max(yb.sum(), 1))
    # --- final model, forecast of the planning season
    m, sc = _fit_level(public, Y, list(range(H - 1)))
    Xf, idxf = _features(Y[H - 1], public)
    pred = m.predict(sc.transform(Xf))
    mu_sc = np.zeros((ns, 2, L))
    for (s, c, l), v in zip(idxf, pred):
        mu_sc[s, c, l] = v
    mu_sc = mu_sc * bias
    # --- size curves
    curves = size_curves(public, de, seasons=tuple(seasons[-2:]))
    share = curves[size_mode]  # [L, ns, Z]
    # --- weekly profile (SQL), smoothed and shrunk towards flat
    pr = run_sql(con, "weekly_profile", elasticity=e_hat)
    prof = np.ones((len(CATEGORIES), W))
    for c in range(len(CATEGORIES)):
        r = pr[pr.cat_idx == c].sort_values("week").rate.to_numpy()
        if len(r) == W and r.sum() > 0:
            r = np.convolve(np.pad(r, 1, mode="edge"), [0.25, 0.5, 0.25], mode="valid")
            r = r / r.mean()
            prof[c] = 0.8 * r + 0.2
    prof = prof / prof.mean(1, keepdims=True)
    # --- weekly forecast with the KNOWN calendar and the planner's elasticity
    lift = (1 - public.disc) ** (-e_hat)  # [W, ns]
    sc_idx = public.style_of * 2 + public.colour_of
    base = mu_sc.reshape(-1, L)[sc_idx]  # [S, L]
    sz = share[:, public.style_of, public.size_of].T  # [S, L]
    mu = (base * sz)[:, :, None] * prof[public.cat_of][:, None, :] / W
    mu = mu * lift.T[public.style_of][:, None, :] * public.elig[:, :, None]
    info = {
        "backtest_wape_sc_loc": wape,
        "alpha_hat": alpha_hat,
        "k_category": curves["k_category"],
        "k_style": curves["k_style"],
        "size_mode": size_mode,
        "bias": bias,
        "forecast_total_fp": float(mu_sc.sum()),
    }
    return Forecast(mu=mu, mu_fp_sc_loc=mu_sc, size_share=share, profile=prof, alpha=alpha_hat, curves=curves, info=info)
