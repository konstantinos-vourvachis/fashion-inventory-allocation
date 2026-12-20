"""Store profiles, clustering, lifecycle, sell-through, seasonal category performance, assortment comparison."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from src.config import CATEGORIES, LOC_IDS
from src.data.schema import PublicData
from src.data.store import connect, run_sql


def store_profiles(public: PublicData, season: int = -1) -> pd.DataFrame:
    con = connect(public)
    mix = run_sql(con, "store_category_mix", season=season)
    h = public.history[public.history.season == season]
    h = h.assign(size_idx=public.size_of[h.sku_idx], col=public.colour_of[h.sku_idx], sidx=public.style_of[h.sku_idx])
    rows = []
    for loc, g in h.groupby("loc_id"):
        m = mix[mix.loc_id == loc].set_index("category")
        units = g.units_sold.sum()
        r = {
            "loc_id": loc,
            "units": units,
            "revenue": (g.units_sold * g.net_price).sum(),
            "avg_unit_price": (g.units_sold * g.net_price).sum() / max(units, 1),
            "mean_size_index": (g.units_sold * g.size_idx).sum() / max(units, 1),
            "core_colour_share": g.loc[g.col == 0, "units_sold"].sum() / max(units, 1),
            "styles_carried": g.sidx.nunique(),
            "data_origin": "SIMULATED",
        }
        for c in CATEGORIES:
            r[f"mix_{c}"] = (m.units.get(c, 0)) / max(m.units.sum(), 1)
        rows.append(r)
    return pd.DataFrame(rows)


def cluster_stores(profiles: pd.DataFrame, k_range=(2, 3), seed: int = 0) -> pd.DataFrame:
    feats = [c for c in profiles.columns if c.startswith("mix_")] + ["mean_size_index", "core_colour_share", "avg_unit_price"]
    X = StandardScaler().fit_transform(profiles[feats])
    best = None
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=20, random_state=seed).fit(X)
        sil = silhouette_score(X, km.labels_)
        if best is None or sil > best[0]:
            best = (sil, k, km.labels_)
    out = profiles[["loc_id"]].copy()
    out["cluster"], out["n_clusters"], out["silhouette"] = best[2], best[1], best[0]
    return out


def lifecycle(public: PublicData, season: int = -1) -> pd.DataFrame:
    """Weekly and cumulative sell-through per category (units sold / units received to date)."""
    h = public.history[public.history.season == season].copy()
    h["cat"] = [CATEGORIES[i] for i in public.cat_of[h.sku_idx]]
    g = h.groupby(["cat", "week"])[["units_sold", "receipts"]].sum().groupby(level=0).cumsum()
    g["cum_sell_through"] = g.units_sold / g.receipts.replace(0, np.nan)
    w = h.groupby(["cat", "week"]).units_sold.sum().rename("weekly_units")
    out = g.join(w).reset_index()
    out["share_of_season_sales"] = out.groupby("cat").weekly_units.transform(lambda s: s / s.sum())
    return out


def sell_through(public: PublicData) -> pd.DataFrame:
    return run_sql(connect(public), "sell_through_style")


def seasonal_category_performance(public: PublicData) -> pd.DataFrame:
    h = public.history.copy()
    h["category"] = [CATEGORIES[i] for i in public.cat_of[h.sku_idx]]
    h["discounted"] = h.net_price < public.price[h.sku_idx] * 0.995
    g = h.groupby(["season", "category"]).apply(
        lambda d: pd.Series(
            {
                "units_sold": d.units_sold.sum(),
                "units_received": d.receipts.sum(),
                "sell_through": d.units_sold.sum() / max(d.receipts.sum(), 1),
                "revenue": (d.units_sold * d.net_price).sum(),
                "share_units_sold_on_discount": d.units_sold[d.discounted].sum() / max(d.units_sold.sum(), 1),
            }
        ),
        include_groups=False,
    )
    return g.reset_index()


def assortment_comparison(public: PublicData, season: int = -1) -> pd.DataFrame:
    h = public.history[public.history.season == season]
    hh = h.assign(r=h.units_sold * h.net_price, sidx=public.style_of[h.sku_idx])
    rev = hh.groupby(["loc_id", "sidx"]).r.sum()
    st = rev.reset_index()
    carried = {l: set(g.sidx) for l, g in st.groupby("loc_id")}
    flag = carried["S01"]
    rows = []
    for l in LOC_IDS:
        c = carried[l]
        rows.append(
            {
                "loc_id": l,
                "styles_carried": len(c),
                "revenue": rev.loc[l].sum(),
                "revenue_per_carried_style": rev.loc[l].sum() / len(c),
                "jaccard_vs_flagship": len(c & flag) / len(c | flag),
                "data_origin": "SIMULATED",
            }
        )
    return pd.DataFrame(rows)
