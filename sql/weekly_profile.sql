-- Weekly demand profile per category: full-price-equivalent sales per in-stock cell-week.
SELECT c.cat_idx, hs.week,
       sum(hs.units_sold * power(greatest(0.0, hs.net_price / c.retail_price), $elasticity * -1)
           * CASE WHEN hs.on_hand_start > 0 THEN 1 ELSE 0 END)
       / greatest(sum(CASE WHEN hs.on_hand_start > 0 THEN 1 ELSE 0 END), 1) AS rate
FROM history hs JOIN catalog c USING (sku_idx)
GROUP BY c.cat_idx, hs.week ORDER BY c.cat_idx, hs.week
