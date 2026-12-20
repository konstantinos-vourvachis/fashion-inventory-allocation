-- Season x SKU x location demand estimate from OBSERVED (censored) sales.
-- 1) de-lift sales to a full-price equivalent using the planner's assumed elasticity
-- 2) divide by the share of weeks the cell was in stock (floor 0.25) to undo stock-out censoring
WITH h AS (
  SELECT hs.season, hs.sku_idx, hs.loc_idx, hs.week, hs.units_sold,
         CASE WHEN hs.on_hand_start > 0 THEN 1 ELSE 0 END AS in_stock,
         greatest(0.0, 1 - hs.net_price / c.retail_price) AS disc
  FROM history hs JOIN catalog c USING (sku_idx))
SELECT season, sku_idx, loc_idx,
       sum(units_sold * power(1 - disc, $elasticity))                              AS fp_sales,
       avg(in_stock)                                                              AS in_stock_frac,
       sum(units_sold * power(1 - disc, $elasticity)) / greatest(avg(in_stock), 0.25) AS demand_est
FROM h GROUP BY season, sku_idx, loc_idx
