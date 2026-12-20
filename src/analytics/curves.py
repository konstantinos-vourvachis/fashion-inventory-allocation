"""Size and colour curves: raw, hierarchical Dirichlet-smoothed, global; plus mismatch consequences."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import gammaln
from scipy.stats import poisson

from src.config import CATEGORIES, LOC_IDS, SIZES
from src.data.schema import PublicData
from src.data.store import connect, run_sql


def demand_estimates(public: PublicData, elasticity: float, con=None) -> pd.DataFrame:
    con = con or connect(public)
    return run_sql(con, "demand_estimate", elasticity=elasticity)


def size_counts(public: PublicData, de: pd.DataFrame, seasons=(-2, -1)) -> np.ndarray:
    """Uncensored size counts n[L, n_styles, Z] pooled over `seasons` and both colours."""
    d = de[de.season.isin(seasons)]
    ns, L, Z = int(public.style_of.max()) + 1, len(LOC_IDS), len(SIZES)
    n = np.zeros((L, ns, Z))
    np.add.at(
        n,
        (d.loc_idx.to_numpy(), public.style_of[d.sku_idx.to_numpy()], public.size_of[d.sku_idx.to_numpy()]),
        d.demand_est.to_numpy(),
    )
    return n


def dm_loglik(n: np.ndarray, prior: np.ndarray, k: float) -> float:
    """Dirichlet-multinomial log marginal likelihood (up to a constant) for groups n[..., Z], prior mean[..., Z]."""
    a = k * prior
    N = n.sum(-1)
    return float((gammaln(k) - gammaln(N + k) + (gammaln(n + a) - gammaln(a)).sum(-1)).sum())


def estimate_strength(n: np.ndarray, prior: np.ndarray, grid=None) -> float:
    grid = np.geomspace(1, 5000, 60) if grid is None else grid
    # DM likelihood is defined for integer counts; round the uncensored estimates
    nr = np.round(n)
    with np.errstate(invalid="ignore"):
        ll = np.nan_to_num([dm_loglik(nr, prior, k) for k in grid], nan=-np.inf)
    return float(grid[int(np.argmax(ll))]) if np.isfinite(ll).any() else float(grid[len(grid) // 2])


def size_curves(public: PublicData, de: pd.DataFrame, seasons=(-2, -1)) -> dict:
    """Return dict of curves. Arrays have shape [L, n_styles, Z] (style level) and category-level tables."""
    n = size_counts(public, de, seasons)  # [L, ns, Z]
    ns = n.shape[1]
    cat_style = np.arange(ns) * len(CATEGORIES) // ns
    # level 0: global category curve
    g_cat = np.stack([n[:, cat_style == c, :].sum((0, 1)) for c in range(len(CATEGORIES))])
    g_cat = g_cat / g_cat.sum(1, keepdims=True)  # [C, Z]
    g = g_cat[cat_style]  # [ns, Z]
    g_style = np.broadcast_to(g[None], n.shape)
    # level 1: local (store x category) raw and smoothed towards the global category curve
    n_lc = np.stack([n[:, cat_style == c, :].sum(1) for c in range(len(CATEGORIES))], axis=1)  # [L, C, Z]
    raw_lc = n_lc / np.maximum(n_lc.sum(-1, keepdims=True), 1e-9)
    prior_lc = np.broadcast_to(g_cat[None], n_lc.shape)
    k1 = estimate_strength(n_lc, prior_lc)
    sm_lc = (np.round(n_lc) + k1 * prior_lc) / (np.round(n_lc).sum(-1, keepdims=True) + k1)
    # level 2: store x style, shrunk towards the store x category curve
    prior_ls = sm_lc[:, cat_style, :]  # [L, ns, Z]
    k2 = estimate_strength(n, prior_ls)
    sm_ls = (np.round(n) + k2 * prior_ls) / (np.round(n).sum(-1, keepdims=True) + k2)
    raw_ls = np.where(n.sum(-1, keepdims=True) > 0, n / np.maximum(n.sum(-1, keepdims=True), 1e-9), g_style)
    return {
        "global": np.array(g_style),
        "local_raw": raw_ls,
        "local_smoothed": sm_ls,
        "cat_global": g_cat,
        "cat_local_raw": raw_lc,
        "cat_local_smoothed": sm_lc,
        "k_category": k1,
        "k_style": k2,
        "counts": n,
    }


def size_curve_table(curves: dict, truth_share: np.ndarray | None = None) -> pd.DataFrame:
    rows = []
    L, C, Z = curves["cat_local_raw"].shape
    for l in range(L):
        for c in range(C):
            for z in range(Z):
                r = {
                    "loc_id": LOC_IDS[l],
                    "category": CATEGORIES[c],
                    "size": SIZES[z],
                    "global_share": curves["cat_global"][c, z],
                    "local_raw_share": curves["cat_local_raw"][l, c, z],
                    "local_smoothed_share": curves["cat_local_smoothed"][l, c, z],
                    "uncensored_units_est": curves["counts"][l][
                        np.arange(curves["counts"].shape[1]) * C // curves["counts"].shape[1] == c
                    ][:, z].sum(),
                }
                if truth_share is not None:
                    r["true_share_SIMULATED_GROUND_TRUTH"] = truth_share[l, c, z]
                rows.append(r)
    return pd.DataFrame(rows)


def tvd(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    return 0.5 * np.abs(p - q).sum(-1)


def size_mismatch_consequence(true_share: np.ndarray, assumed_share: np.ndarray, demand_units: float) -> dict:
    """Exact expected fill/excess when `demand_units` of stock are split by `assumed_share` while true
    size demand is Poisson(demand_units * true_share). Stock total == expected total demand."""
    N = demand_units
    stock = N * assumed_share
    fills, excess = 0.0, 0.0
    for z in range(len(true_share)):
        lam = N * true_share[z]
        s = int(round(stock[z]))
        ks = np.arange(0, int(lam + 12 * np.sqrt(lam + 1) + 20))
        pm = poisson.pmf(ks, lam)
        fills += float((pm * np.minimum(ks, s)).sum())
        excess += float((pm * np.maximum(s - ks, 0)).sum())
    return {"fill_rate": fills / N, "excess_share": excess / N, "tvd": float(tvd(true_share, assumed_share))}


def colour_curves(public: PublicData, de: pd.DataFrame, seasons=(-2, -1), k0: float = 30.0) -> pd.DataFrame:
    """Core-vs-seasonal colour share per store x category (raw and Beta-smoothed towards global)."""
    d = de[de.season.isin(seasons)].copy()
    d["colour_idx"] = public.colour_of[d.sku_idx.to_numpy()]
    d["cat"] = public.cat_of[d.sku_idx.to_numpy()]
    g = d.groupby(["loc_idx", "cat", "colour_idx"]).demand_est.sum().unstack("colour_idx", fill_value=0.0)
    gl = d.groupby(["cat", "colour_idx"]).demand_est.sum().unstack("colour_idx", fill_value=0.0)
    gshare = gl[0] / gl.sum(axis=1)
    rows = []
    for (l, c), r in g.iterrows():
        n = r.sum()
        raw = r[0] / n if n > 0 else np.nan
        sm = (r[0] + k0 * gshare[c]) / (n + k0)
        rows.append(
            {
                "loc_id": LOC_IDS[l],
                "category": CATEGORIES[c],
                "core_share_raw": raw,
                "core_share_smoothed": sm,
                "core_share_global": gshare[c],
                "seasonal_share_smoothed": 1 - sm,
                "uncensored_units_est": n,
            }
        )
    return pd.DataFrame(rows)
