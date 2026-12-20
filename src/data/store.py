"""DuckDB access layer: SQL files in `sql/` run against the planner-visible history only."""

from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd

from src.data.schema import PublicData

SQL_DIR = Path(__file__).resolve().parents[2] / "sql"


def connect(public: PublicData) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(":memory:")
    cat = public.catalog.rename(columns={"retail_price": "retail_price"}).copy()
    cat["sku_idx"] = range(len(cat))
    loc = public.locations.copy()
    loc["loc_idx"] = range(len(loc))
    h = public.history[["season", "week", "sku_idx", "loc_idx", "units_sold", "on_hand_start", "receipts", "net_price"]]
    con.register("catalog", cat)
    con.register("locations", loc)
    con.register("history", h)
    return con


def run_sql(con: duckdb.DuckDBPyConnection, name: str, **params) -> pd.DataFrame:
    sql = (SQL_DIR / f"{name}.sql").read_text()
    used = {k: v for k, v in params.items() if f"${k}" in sql}
    return con.execute(sql, used).df()
