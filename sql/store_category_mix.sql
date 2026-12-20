-- Store x category revenue and units (latest history season) for store profiling / clustering.
SELECT l.loc_id, c.category,
       sum(hs.units_sold) AS units, sum(hs.units_sold * hs.net_price) AS revenue
FROM history hs JOIN catalog c USING (sku_idx) JOIN locations l USING (loc_idx)
WHERE hs.season = $season GROUP BY l.loc_id, c.category ORDER BY l.loc_id, c.category
