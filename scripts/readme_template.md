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
over {{N_SCEN}} scenarios x {{N_SEEDS}} held-out seeds with paired confidence intervals.

{{EXEC_SUMMARY}}

<p align="center"><img src="reports/figures/strategy_comparison.png" alt="Strategy comparison" width="900"></p>
<p align="center"><em>Simulated net contribution, fill rate and stock-outs per strategy (normal scenario, 30 held-out seeds, 95% CIs). Simulated data. <strong>Note the truncated y-axes: the real differences between A, C and D are well under 1%.</strong></em></p>

<p align="center"><img src="reports/figures/dashboard.png" alt="Streamlit dashboard" width="900"></p>

## 2. Problem definition

Decide, before the season starts, **how many units of each SKU to send to each selling location**, keeping a warehouse (DC) reserve for replenishment,
honouring wholesale reservations, store capacity, minimum displays and assortment eligibility; then run weekly replenishment. The commercial
tension is **availability vs excess**:

* Each unit *not* in the right place costs a lost sale (margin + goodwill); in this simulator that is **{{CU_CO_RATIO}}x** the cost of carrying one surplus unit for the whole season.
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

{{RESULTS}}

## 9. Dashboard preview

```bash
streamlit run app/streamlit_app.py
```

![Dashboard](reports/figures/dashboard.png)

Controls: inventory budget, DC reserve, demand assumptions (true vs planner), markdown scenario, wholesale share, goodwill cost, filters (store/category/size),
strategy in focus. Tabs: strategy comparison, allocation heatmap, size/colour curves, inventory evolution, replenishment schedule, stock-out risk, margin/markdown, CSV downloads.
Changing a demand assumption re-runs the optimisation and simulation (tested headlessly with Streamlit's `AppTest`).

## 10. Business recommendations (from the simulated evidence)

{{RECS}}

Full text: [`reports/business_recommendations.md`](reports/business_recommendations.md).

## 11. Where optimisation performs poorly or is assumption-sensitive

{{POOR}}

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
{{INTERVIEW1}}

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
