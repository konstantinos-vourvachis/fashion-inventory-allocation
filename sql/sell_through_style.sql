-- Historical sell-through by style and season (units sold / units received).
SELECT hs.season, c.style_id, c.category,
       sum(hs.units_sold) AS units_sold, sum(hs.receipts) AS units_received,
       sum(hs.units_sold) * 1.0 / nullif(sum(hs.receipts), 0) AS sell_through,
       sum(hs.units_sold * hs.net_price) AS revenue
FROM history hs JOIN catalog c USING (sku_idx)
GROUP BY hs.season, c.style_id, c.category ORDER BY hs.season, c.style_id
