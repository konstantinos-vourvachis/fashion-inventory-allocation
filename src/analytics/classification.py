"""ABC (value) and XYZ (variability) inventory classification, SQL-driven."""

from __future__ import annotations

import pandas as pd

from src.data.schema import PublicData
from src.data.store import connect, run_sql

XYZ_X, XYZ_Y = 0.5, 1.0  # CV thresholds: X <= 0.5 < Y <= 1.0 < Z


def abc_xyz(public: PublicData, elasticity: float, season: int = -1) -> pd.DataFrame:
    con = connect(public)
    abc = run_sql(con, "abc_classes", season=season)
    wk = run_sql(con, "weekly_product_sales", season=season, elasticity=elasticity)
    cv = wk.groupby("product_id").fp_units.agg(["mean", "std"])
    cv["cv"] = cv["std"] / cv["mean"].where(cv["mean"] > 0)
    cv["xyz_class"] = pd.cut(cv["cv"], [-1, XYZ_X, XYZ_Y, 1e9], labels=["X", "Y", "Z"]).astype(str)
    out = abc.merge(cv[["cv", "xyz_class"]], on="product_id", how="left")
    out["abc_xyz"] = out.abc_class + out.xyz_class
    return out
