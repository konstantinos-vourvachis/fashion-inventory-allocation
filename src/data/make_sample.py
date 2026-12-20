"""Write the small SIMULATED sample dataset committed in data/sample (planner-visible tables only; no latent demand)."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.config import load_config
from src.data.generator import generate_world


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="data/sample")
    ap.add_argument("--config", default="configs/default.yaml")
    a = ap.parse_args()
    cfg = load_config(a.config)
    w = generate_world(a.seed, cfg)
    p, out = w.public, Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cat = p.catalog.copy()
    cat["opening_stock"] = p.initial_supply
    cat["wholesale_reservation"] = p.wholesale_res
    cat["supplier_availability"] = p.supplier_avail
    cat["holding_cost_per_week"] = (cat.purchase_cost * cfg.econ.holding_rate_weekly).round(4)
    cat["lost_sales_cost_per_unit"] = (cat.retail_price * cfg.econ.goodwill_rate).round(2)
    cat["lead_time_weeks"] = cfg.rep.supplier_lead_weeks
    cat.to_csv(out / "catalog_sku.csv", index=False)
    p.locations.to_csv(out / "locations.csv", index=False)
    p.history.drop(columns=["sku_idx", "loc_idx"]).to_csv(out / "history_sales_observed.csv.gz", index=False)
    import pandas as pd

    cal = pd.DataFrame({"week": range(1, p.n_weeks + 1), "markdown_pct": p.md_disc, "data_origin": "SIMULATED"})
    cal["promo_styles_discounted"] = [int((p.promo_disc[w] > 0).sum()) for w in range(p.n_weeks)]
    cal["promo_pct"] = [float(p.promo_disc[w].max()) for w in range(p.n_weeks)]
    cal.to_csv(out / "calendar_known.csv", index=False)
    print("wrote sample to", out)


if __name__ == "__main__":
    main()
