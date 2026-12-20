-- ABC classification on revenue of the most recent history season (Pareto cut-offs 80% / 95%).
WITH rev AS (
  SELECT c.product_id, c.category, sum(hs.units_sold * hs.net_price) AS revenue, sum(hs.units_sold) AS units
  FROM history hs JOIN catalog c USING (sku_idx)
  WHERE hs.season = $season GROUP BY c.product_id, c.category),
ranked AS (
  SELECT *, sum(revenue) OVER (ORDER BY revenue DESC, product_id) / sum(revenue) OVER () AS cum_share
  FROM rev)
SELECT product_id, category, revenue, units, cum_share,
       CASE WHEN cum_share - revenue / (SELECT sum(revenue) FROM rev) < 0.80 THEN 'A'
            WHEN cum_share - revenue / (SELECT sum(revenue) FROM rev) < 0.95 THEN 'B' ELSE 'C' END AS abc_class
FROM ranked ORDER BY revenue DESC
