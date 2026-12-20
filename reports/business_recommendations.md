# Business recommendations (from simulated evidence)

> **All numbers in this document come from a SIMULATION on SYNTHETIC data. They are model outputs under stated assumptions, not realised commercial savings, and must not be read as evidence of real-world gains.**

These recommendations follow from the simulated results in `evaluation_report.md`. They describe what the simulator suggests under its assumptions; validate any of them on real data before acting.

## 1. Which allocation logic

- In the normal scenario the highest mean net contribution was **D MILP**.
- Forecast-proportional (C) vs equal split (A): 1,357 [384, 2,330] EUR per season (higher; 95% CI excludes 0).
- MILP placement (D) vs forecast-proportional (C): 732 [334, 1,131] EUR per season (higher; 95% CI excludes 0).
- MILP placement (D) vs equal split (A): 2,089 [1,207, 2,972] EUR per season (higher; 95% CI excludes 0).


Per scenario:
- Scenario `demand_down_20`: best mean net contribution = D MILP (269,936 EUR); D - C = 339 [56, 622] EUR (higher; 95% CI excludes 0).
- Scenario `demand_up_20`: best mean net contribution = D MILP (414,625 EUR); D - C = 736 [405, 1,068] EUR (higher; 95% CI excludes 0).
- Scenario `end_of_season_markdown`: best mean net contribution = D MILP (318,201 EUR); D - C = 572 [254, 890] EUR (higher; 95% CI excludes 0).
- Scenario `extended_lead_time`: best mean net contribution = D MILP (343,778 EUR); D - C = 927 [463, 1,390] EUR (higher; 95% CI excludes 0).
- Scenario `incorrect_size_assumption`: best mean net contribution = D MILP (335,307 EUR); D - C = 543 [195, 891] EUR (higher; 95% CI excludes 0).
- Scenario `limited_inventory`: best mean net contribution = D MILP (300,379 EUR); D - C = 252 [1, 502] EUR (higher; 95% CI excludes 0).
- Scenario `normal`: best mean net contribution = D MILP (352,372 EUR); D - C = 732 [334, 1,131] EUR (higher; 95% CI excludes 0).
- Scenario `sudden_promotion`: best mean net contribution = D MILP (385,062 EUR); D - C = 950 [520, 1,380] EUR (higher; 95% CI excludes 0).

## 2. Availability vs excess stock

The commercial trade-off is quantified in the evaluation report: each extra unit placed in a store reduces the chance of a lost sale but raises holding cost and end-of-season write-down/markdown exposure. In this simulator the cost of a lost sale (margin plus goodwill) is several times the cost of carrying a surplus unit, so planners should lean towards availability, but only up to the forecast-driven quantile; the free-push ablation shows that withholding stock in the warehouse is *not* free when replenishment is slow.

## 3. Wholesale vs DTC

- Across wholesale shares 0%, 5%, 11%, 20% the mean net contribution under policy C was 368,290, 357,349, 348,354, 336,367 EUR (linear slope -1,564 EUR per +1 percentage point of wholesale share).
- Wholesale units are sold at a fixed 50% of retail with zero demand risk; DTC units earn a higher unit margin only when they actually sell. The slope above is the simulator's net answer under its assumptions; it depends on the DTC sell-through level, so it should be re-estimated with real sell-through.

## 4. Caveats

- Based entirely on synthetic data; no real commercial saving is claimed.
- Re-run `make evaluate` with your own cost, lead-time and capacity assumptions in `configs/` before using any number.
