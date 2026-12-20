# Fashion Inventory Allocation, Size Curve Optimization and Replenishment Simulation

![CI](https://github.com/kvourva/fashion-inventory-allocation/actions/workflows/ci.yml/badge.svg)

> **Simulated-data disclosure.** Every dataset in this repository is **synthetic**, produced by a seeded simulator (`src/data/generator.py`).
> VISUELLE 2.0 was investigated but could not be obtained (see [Data](#simulated-data-disclosure)), so **no real observations are used**.
> All results below are **simulation outputs under stated assumptions**. They are **not realised commercial savings** and must not be quoted as such.

## 1. Executive business summary

A European fashion retailer launches a 12-week seasonal collection: 20 styles x 2 colours x 5 sizes = 200 SKUs and **10,000 units** to distribute
across five physical stores, one online channel and wholesale commitments. This repository is an executable decision-support system that
(1) learns size, colour and store profiles from history, (2) builds four allocation strategies under identical commercial restrictions,
(3) replenishes weekly with lead times, safety stock, order-up-to levels, a finite budget and stock transfers, and (4) compares the strategies by Monte Carlo simulation
over 8 scenarios x 30 held-out seeds with paired confidence intervals.

**Headline (simulated, normal scenario, 30 held-out seeds, mean net contribution per season):**

| | Net contribution EUR | Fill rate | Stock-out rate |
|---|---|---|---|
| A equal | 350,282 | 0.891 | 0.119 |
| B history | 346,221 | 0.887 | 0.130 |
| C forecast | 351,639 | 0.893 | 0.119 |
| D MILP | 352,372 | 0.893 | 0.119 |
| D-free (ablation) | 345,186 | 0.884 | 0.126 |

The honest reading:

* The MILP allocation (D) beats the naive baselines clearly but beats the simple forecast-proportional rule (C) only **marginally**:
  D - C = **732 EUR** per season in the normal scenario (95% CI [334, 1,131], +0.21%).
  Across all 8 scenarios D - C ranges +0.08% to +0.27% of C's net contribution.
  D is significantly better than C in 8 scenario(s), significantly worse in 0, and indistinguishable in 0.
* D versus history-proportional (B): 6,151 EUR (95% CI [5,279, 7,023]) in the normal scenario; across scenarios +0.5% to +2.1%.
* Every policy shares the same weekly replenishment engine. That engine repairs much of any initial-allocation error, which is why the
  allocation strategies sit within a few percent of each other. **These are simulated differences under assumed economics, not realised savings.**
* The MILP solved to proven optimality in 90 of 90 solves (max gap 6.6e-07, mean runtime 4.4 s, max 14.3 s).

<p align="center"><img src="reports/figures/strategy_comparison.png" alt="Strategy comparison" width="900"></p>
<p align="center"><em>Simulated net contribution, fill rate and stock-outs per strategy (normal scenario, 30 held-out seeds, 95% CIs). Simulated data. <strong>Note the truncated y-axes: the real differences between A, C and D are well under 1%.</strong></em></p>

<p align="center"><img src="reports/figures/dashboard.png" alt="Streamlit dashboard" width="900"></p>

## 2. Problem definition

Decide, before the season starts, **how many units of each SKU to send to each selling location**, keeping a warehouse (DC) reserve for replenishment,
honouring wholesale reservations, store capacity, minimum displays and assortment eligibility; then run weekly replenishment. The commercial
tension is **availability vs excess**:

* Each unit *not* in the right place costs a lost sale (margin + goodwill); in this simulator that is several times the cost of carrying one surplus unit for the whole season.
* Each surplus unit costs holding, then end-of-season markdown (price x markdown share) and finally write-down to salvage (cost minus salvage value).
* Wholesale units are sold with certainty at 50% of retail, while DTC units earn more only if they sell: reserving stock for wholesale trades certainty for margin.

## 3. Simulated data disclosure

| What | Status |
|---|---|
| Catalogue, prices, costs, stores, capacities, lead times | **SIMULATED** (documented distributions, `src/data/generator.py`, `configs/`) |
| Three history seasons (observed weekly sales, on-hand, net price) | **SIMULATED**, stock-censored (sales never exceed stock) |
| Latent demand of the planning season | **SIMULATED**, lives only in `Truth`; planners never see it (tests enforce this) |
| VISUELLE 2.0 | Investigated, **not used**: access requires the authors' form (`https://humaticslab.github.io/forecasting/visuelle`), nothing scriptable/redistributable |

Generator coverage: product/style/size/colour/category, store and channel, customer demand (negative-binomial around a latent mean), historical
sales, opening stock, purchase cost, retail price, lead time, holding cost, lost-sales cost, store capacity, supplier availability,
markdown percentage, seasonal profile and promotional periods. Randomness is `numpy.random.SeedSequence`-based and deterministic;
**latent demand and observed sales are separate objects** (`Truth` vs `PublicData`). Seeds: development `1000-1009` (design decisions only),
evaluation `5000-5029` (reported results), sensitivity `7000-7007`, demo `42`.

<p align="center"><img src="reports/figures/size_distribution.png" alt="Size curves" width="800"></p>
<p align="center"><img src="reports/figures/store_allocation_heatmap.png" alt="Allocation heatmap" width="800"></p>

## 4. Commercial and economic assumptions

All are assumptions chosen by the author (not measured). They live in `src/config.py` and `configs/*.yaml`.

| Assumption | Value |
|---|---|
| Units bought / wholesale reservation | 10,000 / 4-18% per style-colour (about 11%), shipped at t0 at 50% of retail (certain) |
| Retail price ex VAT (per category) | Outerwear 190, Knitwear 95, Dresses 120, Tops 48, Trousers 88 EUR (x 0.85-1.20 per style) |
| Purchase cost | 30-38% of retail price |
| Holding cost | 0.6% of unit cost per unit-week on hand (stores + DC) |
| Lost-sale cost | lost margin (implicit) + goodwill 15% of net price per lost unit |
| Salvage / liquidation value | 45% of unit cost for unsold units at week 12 |
| Season-end markdown | 20% from week 10 (all styles), true elasticity 1.3-2.2 by category, planner assumes 1.5 |
| Known promotion | 15% off for 6 styles in weeks 7-8 |
| Lead times | supplier -> DC 3 weeks (+1 week with 15% probability per order); DC -> store 2 weeks; DC -> online 1 week; store transfer 1 week |
| Replenishment budget / supplier availability | 12% of the initial buy value; 0 for 15% of SKUs, else 15-45% of the initial buy |
| Shipping | 0.90 EUR/unit to stores, 0.50 EUR/unit online, 1.60 EUR/unit store transfers |
| Capacity (units on hand + inbound) | 1100 / 900 / 750 / 650 / 600 stores, 2600 online |
| Warehouse reserve | >= 40% of non-wholesale stock stays in the DC at t0 (+10 pts for SKUs the supplier cannot resupply) |
| Minimum display | each carried store x style-colour needs >= 4 units and >= 3 distinct sizes; flagship must carry all (waived below the minimum); online min 20% of pushed units |
| Demand-to-supply ratio | expected DTC demand = 0.92 x DTC supply in the normal scenario |

## 5. Mathematical optimisation formulation (Strategy D)

Indices: SKU `i` (200), location `j` (5 stores + online), style-colour group `g(i)`. Let `R_i` = wholesale reservation, `A_i = N_i - R_i`
(non-wholesale stock), `U_i = A_i - ceil(rho_i A_i)` the units that may leave the warehouse at t0 (`rho_i` = DC reserve), `E_ij` eligibility,
`Cap_j` capacity, `D^e_ij` / `D^s_ij` the demand over the early weeks (before the first replenishment can land; 3 weeks) and over the season, both `NegBin(mu, alpha)`
with `mu` from the forecast and `alpha` calibrated on a one-season-ahead backtest.

Decision variables: `x_ij in Z>=0` (units pushed), `y_ij in {0,1}` (size present), `z_gj in {0,1}` (store carries the group), `c_ij >= 0` (expected cell cost), `d_j >= 0` (imbalance).

```
minimise   sum_ij c_ij  +  lambda * sum_j d_j

c_ij >= C_ij(k) + m_ij(k) * (x_ij - k)                    for k = 0..K_ij     (exact epigraph of a convex integer function)
C_ij(x) = cu_i E[(D^e_ij - x)+]  +  phi * cu_i E[(D^s_ij - x)+]  +  co_i E[(x - D^s_ij)+]
m_ij(k) = C_ij(k+1) - C_ij(k)   =  co_i F^s(k)  -  cu_i (1 - F^e(k))  -  phi cu_i (1 - F^s(k))

sum_j x_ij  =  U_i   (D)   or   <= U_i   (D-free ablation)      available stock / warehouse reserve / wholesale reservation (A_i excludes R_i)
sum_i x_ij  <= Cap_j                                           store capacity
x_ij = 0 if E_ij = 0                                           assortment eligibility
sum_{i in g} x_ij >= Dmin * z_gj ;  sum_{i in g} y_ij >= Smin * z_gj ;  y_ij <= x_ij <= M_ij y_ij ;  y_ij <= z_gj      minimum display (store j, group g)
z_gj = 1 for mandatory stores (flagship) unless U cannot cover a display
sum_i x_i,online >= theta * sum_ij x_ij                         online channel inventory
d_j >= +/- ( sum_i x_ij - s_j sum_ij x_ij ),  s_j = forecast share of location j      allocation imbalance (justified: protects stores from starving)
```

* `cu_i` = net margin + goodwill (an unrecoverable early lost sale); `co_i` = write-down `(1-s)c` + average holding + markdown exposure.
  `phi` is the share of post-early demand that replenishment fails to rescue (0.15; calibrated on development seeds from the replenishment fill observed there).
* Solver: OR-Tools `pywraplp` with **SCIP**, single thread. Reported per solve: status, objective, best bound, relative gap, runtime, size.
  **`OPTIMAL` is reported only if the solver status is optimal and the gap is <= 1e-6; otherwise `FEASIBLE` with the gap.** Infeasible inputs are raised as
  `InfeasibleAllocationError` (pre-check) or reported as `INFEASIBLE` (solver proof); both are tested.
* Strategies A-C allocate with weights (equal / last-season sales / forecast) through the **same** restriction machinery: display kits, capacity trimming, online share, integer repair, validation.
* A free-push variant (`D_free_push`, `sum_j x_ij <= U_i`) is kept as a documented ablation.

## 6. Architecture

```mermaid
flowchart LR
  G[Seeded generator<br/>src/data] -->|PublicData: catalogue, censored history, calendars| AN[Analytics + SQL/DuckDB<br/>size and colour curves, ABC/XYZ, clusters]
  G -->|Truth: latent demand| SIM
  AN --> FC[Forecast<br/>Poisson regression + NB dispersion]
  FC --> P[Allocation problem<br/>same budget and restrictions]
  P --> A[A equal] & B[B history] & C[C forecast] & D[D OR-Tools MILP]
  A & B & C & D --> SIM[Weekly simulation<br/>lead times, orders, transfers, ledger]
  SIM --> M[Metrics and paired statistics<br/>8 scenarios x 30 seeds]
  M --> R[reports/ CSV, JSON, figures, markdown]
  M --> UI[Streamlit dashboard]
```

Information barrier: planners (`src/analytics`, `src/optimization`, `decide()` in the engine) receive `PublicData`, forecasts and observed past sales only.
Tests check this by AST scan, by perturbing all latent quantities (plans must not change), and by changing demand after week *k* (decisions up to week *k* must not change).

## 7. Metric definitions

Per run (DTC = stores + online; `W=12`; `D`, `Q`, `Lo` = demand, sold, lost units; `p_t` net price in week `t`; `c` unit cost; `h` weekly holding rate; `g` goodwill rate; `s` salvage rate):

| Metric | Definition |
|---|---|
| Fill rate | sum Q / sum D |
| Stock-out rate | #(SKU-location-weeks with Lo>0) / #(SKU-location-weeks with D>0) |
| Sell-through (DTC) | sum Q / (initial DTC units + supplier receipts) |
| Lost sales units / value | sum Lo ; sum Lo p_t |
| Revenue | sum Q p_t + wholesale units x wholesale price |
| Gross margin | Revenue - c x (units sold DTC + wholesale units) |
| Average inventory | mean over weeks of end-of-week units on hand (stores+online+DC) |
| Weeks of supply | average inventory / (sum Q / W) |
| Inventory turnover | DTC cost of goods sold / average inventory value at cost (per season) |
| Ending inventory | units on hand + in transit after week 12 |
| Holding cost | h x sum_t sum (end-of-week on hand x c) |
| Markdown cost | sum Q x list price x markdown % (promotional discounts reported separately) |
| Excess stock cost | (1 - s) x c x ending inventory |
| Net contribution | Revenue + salvage s c x ending inv. - purchase cost (initial + replenishment) - holding - shipping/transfers - goodwill g x lost value |
| Identity (tested) | Net contribution = Gross margin - excess stock cost - holding - shipping - goodwill |
| Allocation efficiency | sum min(x_ij, D_ij over first 3 weeks) / sum x_ij: share of pushed units that find a buyer at the allocated location |

## 8. Measured simulation results

Evaluation design: **8 scenarios x 30 held-out seeds x 5 policies**; demand is identical across policies within each seed and scenario (common random numbers),
so differences are paired. Development seeds (1000-1009) were used for design decisions only.

### 8.1 Normal scenario

| Policy | Net contribution EUR [95% CI] | Revenue EUR | Fill rate | Stock-out rate | Sell-through (DTC) | Lost sales EUR | Ending inv. units | Holding EUR | Markdown EUR | Alloc. efficiency |
|---|---|---|---|---|---|---|---|---|---|---|
| A equal | 350,282 [343,995, 356,569] | 709,876 | 0.891 | 0.119 | 0.726 | 85,500 | 2,775 | 11,952 | 37,981 | 0.857 |
| B history | 346,221 [339,688, 352,753] | 705,756 | 0.887 | 0.130 | 0.722 | 89,620 | 2,822 | 11,953 | 38,100 | 0.889 |
| C forecast | 351,639 [345,113, 358,166] | 711,061 | 0.893 | 0.119 | 0.727 | 84,314 | 2,768 | 11,854 | 37,918 | 0.904 |
| D-free (ablation) | 345,186 [338,579, 351,794] | 704,272 | 0.884 | 0.126 | 0.721 | 91,104 | 2,831 | 11,653 | 37,714 | 0.929 |
| D MILP | 352,372 [345,836, 358,908] | 711,786 | 0.893 | 0.119 | 0.728 | 83,590 | 2,762 | 11,845 | 37,904 | 0.903 |

### 8.2 Paired differences, net contribution (EUR per season)

| Contrast | Mean diff [95% t-CI] | Bootstrap CI | p (paired t) | Seeds A better | Reading |
|---|---|---|---|---|---|
| D MILP - C forecast | 732 [334, 1,131] | [366, 1,115] | 0.000758 | 77% | higher; 95% CI excludes 0 |
| D MILP - A equal | 2,089 [1,207, 2,972] | [1,262, 2,922] | 3.95e-05 | 73% | higher; 95% CI excludes 0 |
| D MILP - B history | 6,151 [5,279, 7,023] | [5,326, 6,958] | 9.07e-15 | 100% | higher; 95% CI excludes 0 |
| C forecast - A equal | 1,357 [384, 2,330] | [429, 2,247] | 0.00789 | 73% | higher; 95% CI excludes 0 |
| B history - A equal | -4,062 [-5,257, -2,867] | [-5,173, -2,988] | 1.21e-07 | 17% | lower; 95% CI excludes 0 |
| D MILP - D-free (ablation) | 7,186 [6,059, 8,312] | [6,127, 8,232] | 1.16e-13 | 97% | higher; 95% CI excludes 0 |

### 8.3 Fill rate and stock-out rate: D versus C and B (normal scenario)

| Contrast | Mean diff [95% t-CI] | Bootstrap CI | p (paired t) | Seeds A better | Reading |
|---|---|---|---|---|---|
| D MILP - C forecast | 0.0004 [0.0001, 0.0008] | [0.0001, 0.0008] | 0.0211 | 73% | higher; 95% CI excludes 0 |
| D MILP - A equal | 0.0020 [0.0009, 0.0030] | [0.0010, 0.0029] | 0.000463 | 73% | higher; 95% CI excludes 0 |
| D MILP - B history | 0.0065 [0.0054, 0.0075] | [0.0055, 0.0074] | 1.25e-13 | 100% | higher; 95% CI excludes 0 |
| C forecast - A equal | 0.0015 [0.0004, 0.0026] | [0.0005, 0.0025] | 0.00769 | 70% | higher; 95% CI excludes 0 |
| B history - A equal | -0.0045 [-0.0058, -0.0032] | [-0.0057, -0.0033] | 4.95e-08 | 7% | lower; 95% CI excludes 0 |
| D MILP - D-free (ablation) | 0.0094 [0.0076, 0.0112] | [0.0078, 0.0111] | 1.47e-11 | 97% | higher; 95% CI excludes 0 |
| D MILP - C forecast | -0.0005 [-0.0012, 0.0001] | [-0.0012, 0.0001] | 0.107 | 30% | not distinguishable from 0 (95% CI spans 0) |
| D MILP - A equal | -0.0004 [-0.0018, 0.0010] | [-0.0017, 0.0010] | 0.568 | 53% | not distinguishable from 0 (95% CI spans 0) |
| D MILP - B history | -0.0108 [-0.0121, -0.0096] | [-0.0120, -0.0096] | 5.77e-17 | 0% | lower; 95% CI excludes 0 |
| C forecast - A equal | 0.0001 [-0.0014, 0.0017] | [-0.0012, 0.0016] | 0.85 | 60% | not distinguishable from 0 (95% CI spans 0) |
| B history - A equal | 0.0104 [0.0088, 0.0120] | [0.0090, 0.0120] | 7.68e-14 | 100% | higher; 95% CI excludes 0 |
| D MILP - D-free (ablation) | -0.0071 [-0.0086, -0.0055] | [-0.0085, -0.0057] | 2.93e-10 | 3% | lower; 95% CI excludes 0 |

### 8.4 Net contribution by scenario (EUR, mean over seeds)

| scenario | A equal | B history | C forecast | D MILP | D-free (ablation) |
|---|---|---|---|---|---|
| demand_down_20 | 268,958 | 264,472 | 269,597 | 269,936 | 265,772 |
| demand_up_20 | 411,721 | 408,334 | 413,888 | 414,625 | 405,163 |
| end_of_season_markdown | 315,591 | 312,851 | 317,629 | 318,201 | 314,180 |
| extended_lead_time | 341,589 | 337,673 | 342,851 | 343,778 | 336,246 |
| incorrect_size_assumption | 333,223 | 329,870 | 334,764 | 335,307 | 328,136 |
| limited_inventory | 298,335 | 299,032 | 300,127 | 300,379 | 298,354 |
| normal | 350,282 | 346,221 | 351,639 | 352,372 | 345,186 |
| sudden_promotion | 382,128 | 379,057 | 384,112 | 385,062 | 375,716 |

### 8.5 D minus C by scenario (EUR, paired 95% CI)

| Scenario | D - C | D - B | D - A | Reading (D vs C) |
|---|---|---|---|---|
| demand_down_20 | 339 [56, 622] | 5,465 | 978 | better |
| demand_up_20 | 736 [405, 1,068] | 6,291 | 2,904 | better |
| end_of_season_markdown | 572 [254, 890] | 5,350 | 2,611 | better |
| extended_lead_time | 927 [463, 1,390] | 6,105 | 2,189 | better |
| incorrect_size_assumption | 543 [195, 891] | 5,437 | 2,084 | better |
| limited_inventory | 252 [1, 502] | 1,347 | 2,044 | better |
| normal | 732 [334, 1,131] | 6,151 | 2,089 | better |
| sudden_promotion | 950 [520, 1,380] | 6,004 | 2,934 | better |

### 8.6 Solver (Strategy D)

| Model | solves | proven OPTIMAL | FEASIBLE only | INFEASIBLE/other | max rel. gap | mean runtime s | p95 runtime s | max runtime s | variables | integer vars | constraints |
|---|---|---|---|---|---|---|---|---|---|---|---|
| D_free_push | 90 | 89 | 1 | 0 | 1.04e-06 | 4.91 | 8.79 | 45.32 | 3028.0 | 2003.0 | 26209.0 |
| D_optimized | 90 | 90 | 0 | 0 | 6.64e-07 | 4.44 | 8.72 | 14.29 | 3028.0 | 2003.0 | 26209.0 |

`OPTIMAL` appears only where SCIP proved it and the computed gap is <= 1e-6.

### 8.7 Figures

![Strategy comparison](reports/figures/strategy_comparison.png)
![Confidence intervals](reports/figures/simulation_confidence_intervals.png)
![Stock-out comparison](reports/figures/stockout_comparison.png)
![Store heatmap](reports/figures/store_allocation_heatmap.png)
![Inventory evolution](reports/figures/inventory_evolution.png)
![Size distribution](reports/figures/size_distribution.png)
![Margin sensitivity](reports/figures/margin_sensitivity.png)

Everything above is regenerated from `reports/*.csv`; see also `reports/evaluation_report.md` and `reports/sensitivity_analysis.csv`.

## 9. Dashboard preview

```bash
streamlit run app/streamlit_app.py
```

![Dashboard](reports/figures/dashboard.png)

Controls: inventory budget, DC reserve, demand assumptions (true vs planner), markdown scenario, wholesale share, goodwill cost, filters (store/category/size),
strategy in focus. Tabs: strategy comparison, allocation heatmap, size/colour curves, inventory evolution, replenishment schedule, stock-out risk, margin/markdown, CSV downloads.
Changing a demand assumption re-runs the optimisation and simulation (tested headlessly with Streamlit's `AppTest`).

## 10. Business recommendations (from the simulated evidence)

1. **Use forecast-based allocation as the baseline; treat the MILP as a refinement, not a breakthrough.** In this simulation it adds +0.08% to +0.27% net contribution over C, depending on scenario.
2. **Do not allocate in proportion to last season's sales (B)** when history is stock-censored: D beats B with a CI excluding 0 in 8 of 8 scenarios, and B is significantly worse than even equal allocation (A) in the normal scenario.
3. **Keep a warehouse reserve and invest in the replenishment loop.** Replenishment, not the initial split, drives most of the outcome here; the per-policy spread is small compared with the scenario spread.
4. **Do not let this MILP decide hold-back.** The free-push ablation (stock may stay in the DC) is worse than forced placement in every scenario because of the DC-to-store lead time.
5. **Pilot before believing any of this**: the evidence is simulated.

Full text: [`reports/business_recommendations.md`](reports/business_recommendations.md).

## 11. Where optimisation performs poorly or is assumption-sensitive

**Scenarios where D has no demonstrable advantage over the forecast-proportional rule C:**

* none: D was significantly better than C in every scenario (but see the effect sizes above).

**The free-push ablation (`D_free_push`) is the clearest failure.** When the MILP may also decide how much stock to keep in the warehouse, it underperforms forced placement
(D - D_free_push is positive in 8 of 8 scenarios, mean 6,363 EUR). The model assigns zero cost to stock that stays in the DC, but a unit
sent late (DC to store lead time of 2 weeks) is a lost sale; the formulation is mis-specified for hold-back decisions. This was found on development seeds, which is why the reported D only places stock.

**Assumption sensitivity (normal scenario, 8 separate seeds, 39 parameter points).** The advantage of D over C is small everywhere, and in 25 of 39 sensitivity points its 95% CI spans 0.
It does not collapse under a biased forecast (D - C is +507 to +1,484 EUR across forecast_bias 0.7-1.3), which means the tested bias did not break it; it is, however, never large either: the largest gap in the sweep is 1,921 EUR (~0.5% of net contribution).
It is largest where store lead times are long (D - C = 429 EUR at 1 week, 1,921 EUR at 4 weeks), because early placement then matters more; it is smallest when the markdown depth is high.
The sweeps use 8 seeds, so individual points are noisy (wide CIs). An aggressive DC reserve below ~25% is **infeasible** (pushable stock exceeds store capacity): the solver proves it and the code raises, it does not fake a plan.

## 12. Limitations

* Synthetic world; demand, elasticities, costs and forecast errors are the author's assumptions. History and planning season come from the same generator, so the forecast is probably better than in real retail.
* The replenishment engine is identical for all policies; the conclusions concern *initial allocation given this engine*.
* Stock-out censoring in history is corrected heuristically (in-stock share, floor 0.25).
* Economic parameters are assumptions; see the sensitivity table for their influence. No real commercial saving is claimed anywhere.
* The Docker image could not be built in the authoring sandbox (no Docker daemon); the Dockerfile is provided but unverified.
* VISUELLE 2.0 is not integrated.

## 13. Reproduction

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.lock && pip install -e . --no-deps      # or: make setup
make test            # unit + integration + dashboard tests
make optimize        # solve/compare strategies for one simulated world, prints solver status/gap/runtime
make simulate        # full evaluation (8 scenarios x 30 seeds x 5 policies + sensitivity + size study); ~25 min on 4 cores
make evaluate-small  # the deterministic CI simulation (runs twice, requires identical output)
make dashboard       # Streamlit app
docker build -t fashion-allocation . && docker run -p 8501:8501 fashion-allocation   # not verified in the authoring sandbox
```

Everything under `reports/` is regenerated by `make simulate`. `reports/run_manifest.json` records the code commit, package versions, seeds, configuration hash and file checksums.
Solver runtimes and timings vary by machine; simulation results are deterministic for a given software environment (SCIP single-threaded).

## 14. Repository layout

```
configs/      default.yaml, ci_small.yaml            data/sample/   small simulated export
src/data/     generator, schema, DuckDB store        sql/           SQL used by analytics
src/analytics size/colour curves, forecast, ABC/XYZ  notebooks/     executed walkthrough
src/optimization problem, strategies A-C, MILP (D)   app/           Streamlit dashboard
src/simulation engine, replenishment, scenarios      tests/         pytest suite
src/evaluation metrics, runner, stats, pipeline, figures, reporting
reports/      all outputs                            .github/workflows/ci.yml
```

## 15. Three interview questions

**1. Your optimiser barely beats (or does not beat) a forecast-proportional rule. Why build it?**
Because the point of the exercise is to *measure* whether it is worth it, and the answer here is: modestly. D matches or slightly beats C (732 EUR, +0.21% in the normal scenario),
but it gives an auditable solver status and gap, handles display, capacity, wholesale and online restrictions jointly in one model, and its edge is larger when store lead times are long.
It is not larger under limited inventory (D - C is the smallest there). I would deploy C first and keep D as the constrained-planning tool, and I would say so in the interview rather than oversell a 0.21% effect.

**2. How do you know the simulation is not leaking future demand into the decisions?**
Latent demand lives in a `Truth` object that the planning packages never import (AST test); plans are bit-identical when every latent quantity is perturbed; and the
weekly decision function takes only stock, pipelines and *past* observed sales: a test replaces demand after week *k* with random numbers and asserts
all shipments, orders and transfers up to week *k* are identical. Evaluation seeds are disjoint from development seeds, and every design change (for example the two-horizon cost and the recourse parameter) was made on development seeds only.

**3. When would you refuse to trust the confidence intervals in this repository?**
The intervals measure *seed-to-seed* variability inside one simulator (paired t and bootstrap over 30 seeds). They say nothing about model risk: if real elasticities, lead-time
variability or forecast errors differ from the simulator's, the ranking can change. The sensitivity sweeps show which assumptions move the answer; but the only real validation would be a
back-test or controlled pilot on real sales, stock and lead-time data.

## 16. Citation / data note

VISUELLE 2.0: Skenderi, Joppi, Denitto, Scarpa, Cristani, *The Multi-Modal Universe of Fast-Fashion: the Visuelle 2.0 Benchmark*, CVPR Workshops 2022. Not used or redistributed here.
Code licence: MIT (original code only).
