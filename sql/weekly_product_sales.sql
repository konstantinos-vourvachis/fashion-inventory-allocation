-- Weekly product (style-colour) sales for XYZ demand-variability classification.
SELECT c.product_id, hs.week, sum(hs.units_sold * power(greatest(0.0, hs.net_price / c.retail_price), $elasticity * -1)) AS fp_units
FROM history hs JOIN catalog c USING (sku_idx)
WHERE hs.season = $season GROUP BY c.product_id, hs.week
