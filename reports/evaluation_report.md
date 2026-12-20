# Evaluation report

> **All numbers in this document come from a SIMULATION on SYNTHETIC data. They are model outputs under stated assumptions, not realised commercial savings, and must not be read as evidence of real-world gains.**

## 1. Design

- Data: fully **simulated** retail world (see README 'Simulated data disclosure'). VISUELLE 2.0 was investigated but its files are not obtainable without the authors' download form, so **no real observations are used**.
- Evaluation seeds: **30** held-out seeds (5000-5029). Development seeds (1000-1009) were used for all design decisions and never for reporting.
- Scenarios: **8** (normal, demand_up_20, demand_down_20, extended_lead_time, sudden_promotion, incorrect_size_assumption, end_of_season_markdown, limited_inventory). Policies: A equal, B history, C forecast, D MILP, D-free (ablation).
- Simulation runs: 1,200 (= 8 scenarios x 30 seeds x 5 policies). Within every seed x scenario all policies face the **same** latent demand and supplier-delay draws (common random numbers); differences are paired across seeds.
- Allocation strategies differ only in the initial placement of the same pushable stock; all policies then use the identical weekly replenishment engine, forecast and budget.

## 2. Normal scenario - policy comparison

| Policy | Net contribution EUR [95% CI] | Revenue EUR | Fill rate | Stock-out rate | Sell-through (DTC) | Lost sales EUR | Ending inv. units | Holding EUR | Markdown EUR | Alloc. efficiency |
|---|---|---|---|---|---|---|---|---|---|---|
| A equal | 350,282 [343,995, 356,569] | 709,876 | 0.891 | 0.119 | 0.726 | 85,500 | 2,775 | 11,952 | 37,981 | 0.857 |
| B history | 346,221 [339,688, 352,753] | 705,756 | 0.887 | 0.130 | 0.722 | 89,620 | 2,822 | 11,953 | 38,100 | 0.889 |
| C forecast | 351,639 [345,113, 358,166] | 711,061 | 0.893 | 0.119 | 0.727 | 84,314 | 2,768 | 11,854 | 37,918 | 0.904 |
| D-free (ablation) | 345,186 [338,579, 351,794] | 704,272 | 0.884 | 0.126 | 0.721 | 91,104 | 2,831 | 11,653 | 37,714 | 0.929 |
| D MILP | 352,372 [345,836, 358,908] | 711,786 | 0.893 | 0.119 | 0.728 | 83,590 | 2,762 | 11,845 | 37,904 | 0.903 |

### Paired differences (normal scenario)

| Contrast | Mean diff [95% t-CI] | Bootstrap CI | p (paired t) | Seeds A better | Reading |
|---|---|---|---|---|---|
| D MILP - C forecast | 732 [334, 1,131] | [366, 1,115] | 0.000758 | 77% | higher; 95% CI excludes 0 |
| D MILP - A equal | 2,089 [1,207, 2,972] | [1,262, 2,922] | 3.95e-05 | 73% | higher; 95% CI excludes 0 |
| D MILP - B history | 6,151 [5,279, 7,023] | [5,326, 6,958] | 9.07e-15 | 100% | higher; 95% CI excludes 0 |
| C forecast - A equal | 1,357 [384, 2,330] | [429, 2,247] | 0.00789 | 73% | higher; 95% CI excludes 0 |
| B history - A equal | -4,062 [-5,257, -2,867] | [-5,173, -2,988] | 1.21e-07 | 17% | lower; 95% CI excludes 0 |
| D MILP - D-free (ablation) | 7,186 [6,059, 8,312] | [6,127, 8,232] | 1.16e-13 | 97% | higher; 95% CI excludes 0 |

Fill rate differences:

| Contrast | Mean diff [95% t-CI] | Bootstrap CI | p (paired t) | Seeds A better | Reading |
|---|---|---|---|---|---|
| D MILP - C forecast | 0.0004 [0.0001, 0.0008] | [0.0001, 0.0008] | 0.0211 | 73% | higher; 95% CI excludes 0 |
| D MILP - A equal | 0.0020 [0.0009, 0.0030] | [0.0010, 0.0029] | 0.000463 | 73% | higher; 95% CI excludes 0 |
| D MILP - B history | 0.0065 [0.0054, 0.0075] | [0.0055, 0.0074] | 1.25e-13 | 100% | higher; 95% CI excludes 0 |
| C forecast - A equal | 0.0015 [0.0004, 0.0026] | [0.0005, 0.0025] | 0.00769 | 70% | higher; 95% CI excludes 0 |
| B history - A equal | -0.0045 [-0.0058, -0.0032] | [-0.0057, -0.0033] | 4.95e-08 | 7% | lower; 95% CI excludes 0 |
| D MILP - D-free (ablation) | 0.0094 [0.0076, 0.0112] | [0.0078, 0.0111] | 1.47e-11 | 97% | higher; 95% CI excludes 0 |

Stock-out rate differences:

| Contrast | Mean diff [95% t-CI] | Bootstrap CI | p (paired t) | Seeds A better | Reading |
|---|---|---|---|---|---|
| D MILP - C forecast | -0.0005 [-0.0012, 0.0001] | [-0.0012, 0.0001] | 0.107 | 30% | not distinguishable from 0 (95% CI spans 0) |
| D MILP - A equal | -0.0004 [-0.0018, 0.0010] | [-0.0017, 0.0010] | 0.568 | 53% | not distinguishable from 0 (95% CI spans 0) |
| D MILP - B history | -0.0108 [-0.0121, -0.0096] | [-0.0120, -0.0096] | 5.77e-17 | 0% | lower; 95% CI excludes 0 |
| C forecast - A equal | 0.0001 [-0.0014, 0.0017] | [-0.0012, 0.0016] | 0.85 | 60% | not distinguishable from 0 (95% CI spans 0) |
| B history - A equal | 0.0104 [0.0088, 0.0120] | [0.0090, 0.0120] | 7.68e-14 | 100% | higher; 95% CI excludes 0 |
| D MILP - D-free (ablation) | -0.0071 [-0.0086, -0.0055] | [-0.0085, -0.0057] | 2.93e-10 | 3% | lower; 95% CI excludes 0 |

## 3. All scenarios

Mean net contribution (EUR):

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

Mean fill rate:

| scenario | A equal | B history | C forecast | D MILP | D-free (ablation) |
|---|---|---|---|---|---|
| demand_down_20 | 0.937 | 0.930 | 0.938 | 0.938 | 0.931 |
| demand_up_20 | 0.835 | 0.832 | 0.837 | 0.837 | 0.827 |
| end_of_season_markdown | 0.767 | 0.766 | 0.769 | 0.769 | 0.765 |
| extended_lead_time | 0.878 | 0.874 | 0.880 | 0.881 | 0.871 |
| incorrect_size_assumption | 0.864 | 0.860 | 0.865 | 0.866 | 0.856 |
| limited_inventory | 0.712 | 0.713 | 0.714 | 0.714 | 0.712 |
| normal | 0.891 | 0.887 | 0.893 | 0.893 | 0.884 |
| sudden_promotion | 0.854 | 0.852 | 0.857 | 0.857 | 0.847 |

Mean stock-out rate:

| scenario | A equal | B history | C forecast | D MILP | D-free (ablation) |
|---|---|---|---|---|---|
| demand_down_20 | 0.073 | 0.083 | 0.072 | 0.072 | 0.078 |
| demand_up_20 | 0.176 | 0.185 | 0.176 | 0.175 | 0.183 |
| end_of_season_markdown | 0.224 | 0.233 | 0.225 | 0.224 | 0.227 |
| extended_lead_time | 0.131 | 0.141 | 0.131 | 0.131 | 0.139 |
| incorrect_size_assumption | 0.142 | 0.151 | 0.142 | 0.142 | 0.149 |
| limited_inventory | 0.287 | 0.292 | 0.288 | 0.288 | 0.290 |
| normal | 0.119 | 0.130 | 0.119 | 0.119 | 0.126 |
| sudden_promotion | 0.156 | 0.167 | 0.158 | 0.157 | 0.165 |

Mean ending inventory (units):

| scenario | A equal | B history | C forecast | D MILP | D-free (ablation) |
|---|---|---|---|---|---|
| demand_down_20 | 3,848 | 3,884 | 3,844 | 3,843 | 3,878 |
| demand_up_20 | 1,916 | 1,946 | 1,900 | 1,895 | 1,977 |
| end_of_season_markdown | 1,401 | 1,406 | 1,376 | 1,373 | 1,414 |
| extended_lead_time | 2,880 | 2,927 | 2,873 | 2,865 | 2,936 |
| incorrect_size_assumption | 3,004 | 3,040 | 2,994 | 2,991 | 3,060 |
| limited_inventory | 904 | 892 | 886 | 884 | 900 |
| normal | 2,775 | 2,822 | 2,768 | 2,762 | 2,831 |
| sudden_promotion | 2,371 | 2,397 | 2,350 | 2,345 | 2,430 |

### Paired net-contribution differences by scenario

| Scenario | D MILP - C forecast EUR [95% CI] | p | Reading |
|---|---|---|---|
| demand_down_20 | 339 [56, 622] | 0.0207 | higher; 95% CI excludes 0 |
| demand_up_20 | 736 [405, 1,068] | 9.16e-05 | higher; 95% CI excludes 0 |
| end_of_season_markdown | 572 [254, 890] | 0.000953 | higher; 95% CI excludes 0 |
| extended_lead_time | 927 [463, 1,390] | 0.000316 | higher; 95% CI excludes 0 |
| incorrect_size_assumption | 543 [195, 891] | 0.00342 | higher; 95% CI excludes 0 |
| limited_inventory | 252 [1, 502] | 0.049 | higher; 95% CI excludes 0 |
| normal | 732 [334, 1,131] | 0.000758 | higher; 95% CI excludes 0 |
| sudden_promotion | 950 [520, 1,380] | 9.74e-05 | higher; 95% CI excludes 0 |

| Scenario | D MILP - A equal EUR [95% CI] | p | Reading |
|---|---|---|---|
| demand_down_20 | 978 [332, 1,624] | 0.00431 | higher; 95% CI excludes 0 |
| demand_up_20 | 2,904 [1,890, 3,917] | 2.36e-06 | higher; 95% CI excludes 0 |
| end_of_season_markdown | 2,611 [1,993, 3,229] | 1.63e-09 | higher; 95% CI excludes 0 |
| extended_lead_time | 2,189 [1,242, 3,135] | 5.37e-05 | higher; 95% CI excludes 0 |
| incorrect_size_assumption | 2,084 [1,268, 2,901] | 1.37e-05 | higher; 95% CI excludes 0 |
| limited_inventory | 2,044 [1,238, 2,850] | 1.52e-05 | higher; 95% CI excludes 0 |
| normal | 2,089 [1,207, 2,972] | 3.95e-05 | higher; 95% CI excludes 0 |
| sudden_promotion | 2,934 [2,025, 3,843] | 3.11e-07 | higher; 95% CI excludes 0 |

| Scenario | C forecast - A equal EUR [95% CI] | p | Reading |
|---|---|---|---|
| demand_down_20 | 639 [58, 1,221] | 0.0323 | higher; 95% CI excludes 0 |
| demand_up_20 | 2,167 [1,127, 3,208] | 0.000197 | higher; 95% CI excludes 0 |
| end_of_season_markdown | 2,039 [1,437, 2,641] | 1.32e-07 | higher; 95% CI excludes 0 |
| extended_lead_time | 1,262 [211, 2,313] | 0.0203 | higher; 95% CI excludes 0 |
| incorrect_size_assumption | 1,541 [804, 2,279] | 0.00019 | higher; 95% CI excludes 0 |
| limited_inventory | 1,792 [961, 2,624] | 0.00013 | higher; 95% CI excludes 0 |
| normal | 1,357 [384, 2,330] | 0.00789 | higher; 95% CI excludes 0 |
| sudden_promotion | 1,984 [1,067, 2,901] | 0.000125 | higher; 95% CI excludes 0 |

## 4. Optimisation solver results

| Model | solves | proven OPTIMAL | FEASIBLE only | INFEASIBLE/other | max rel. gap | mean runtime s | p95 runtime s | max runtime s | variables | integer vars | constraints |
|---|---|---|---|---|---|---|---|---|---|---|---|
| D_free_push | 90 | 89 | 1 | 0 | 1.04e-06 | 4.91 | 8.79 | 45.32 | 3028.0 | 2003.0 | 26209.0 |
| D_optimized | 90 | 90 | 0 | 0 | 6.64e-07 | 4.44 | 8.72 | 14.29 | 3028.0 | 2003.0 | 26209.0 |

`OPTIMAL` is only reported when the solver proves optimality (relative gap <= 1e-6); anything else is labelled `FEASIBLE` with its gap.

## 5. Sensitivity analysis

Seeds: 7000-7007 (separate from development and evaluation seeds); scenario 'normal'.

| Parameter | Value | Mean net contribution C (EUR) | D - C [95% CI] | D vs C | C - A [95% CI] | D - D-free [95% CI] |
|---|---|---|---|---|---|---|
| dc_reserve_frac | 0.3 | 351,320 | 675 [-368, 1,717] | not distinguishable from 0 (95% CI spans 0) | 1,996 [418, 3,574] | 10,348 [4,868, 15,829] |
| dc_reserve_frac | 0.4 | 349,404 | 736 [-110, 1,581] | not distinguishable from 0 (95% CI spans 0) | 2,198 [891, 3,504] | 8,799 [3,611, 13,988] |
| dc_reserve_frac | 0.55 | 343,522 | 946 [304, 1,589] | higher | 1,267 [291, 2,244] | 5,400 [1,922, 8,878] |
| dc_reserve_frac | 0.7 | 333,377 | 1,327 [466, 2,188] | higher | 871 [-944, 2,686] | 1,965 [-4, 3,933] |
| demand_volatility_alpha | 0.1 | 354,781 | 1,097 [568, 1,627] | higher | 960 [-1,300, 3,219] | 8,551 [4,546, 12,556] |
| demand_volatility_alpha | 0.2 | 349,404 | 736 [-110, 1,581] | not distinguishable from 0 (95% CI spans 0) | 2,198 [891, 3,504] | 8,799 [3,611, 13,988] |
| demand_volatility_alpha | 0.4 | 338,821 | 832 [-5, 1,668] | not distinguishable from 0 (95% CI spans 0) | 2,443 [486, 4,400] | 9,460 [5,367, 13,554] |
| forecast_bias | 0.7 | 346,787 | 980 [411, 1,550] | higher | 2,410 [403, 4,418] | 18,713 [10,572, 26,854] |
| forecast_bias | 0.85 | 348,597 | 507 [-135, 1,149] | not distinguishable from 0 (95% CI spans 0) | 1,802 [84, 3,519] | 12,886 [5,775, 19,998] |
| forecast_bias | 1.0 | 349,404 | 736 [-110, 1,581] | not distinguishable from 0 (95% CI spans 0) | 2,198 [891, 3,504] | 8,799 [3,611, 13,988] |
| forecast_bias | 1.15 | 348,382 | 1,148 [206, 2,089] | higher | 1,539 [-814, 3,892] | 5,731 [1,618, 9,844] |
| forecast_bias | 1.3 | 348,637 | 1,484 [758, 2,209] | higher | 2,525 [634, 4,416] | 4,925 [1,302, 8,548] |
| goodwill_rate | 0.0 | 361,237 | 369 [-219, 956] | not distinguishable from 0 (95% CI spans 0) | 1,703 [300, 3,106] | 8,193 [2,706, 13,679] |
| goodwill_rate | 0.15 | 349,404 | 736 [-110, 1,581] | not distinguishable from 0 (95% CI spans 0) | 2,198 [891, 3,504] | 8,802 [3,632, 13,973] |
| goodwill_rate | 0.3 | 337,551 | 949 [344, 1,554] | higher | 2,377 [977, 3,778] | 9,698 [4,272, 15,124] |
| goodwill_rate | 0.5 | 321,728 | 798 [-126, 1,722] | not distinguishable from 0 (95% CI spans 0) | 2,738 [767, 4,709] | 9,479 [3,108, 15,850] |
| holding_rate_weekly | 0.003 | 355,252 | 705 [128, 1,282] | higher | 2,110 [905, 3,315] | 8,915 [3,601, 14,229] |
| holding_rate_weekly | 0.006 | 349,404 | 736 [-110, 1,581] | not distinguishable from 0 (95% CI spans 0) | 2,198 [891, 3,504] | 8,799 [3,611, 13,988] |
| holding_rate_weekly | 0.012 | 338,147 | 290 [-538, 1,117] | not distinguishable from 0 (95% CI spans 0) | 1,886 [295, 3,476] | 8,728 [2,978, 14,477] |
| late_underage_share_phi | 0.0 | 349,404 | 721 [-172, 1,614] | not distinguishable from 0 (95% CI spans 0) | 2,198 [891, 3,504] | 15,349 [7,453, 23,246] |
| late_underage_share_phi | 0.15 | 349,404 | 736 [-110, 1,581] | not distinguishable from 0 (95% CI spans 0) | 2,198 [891, 3,504] | 8,799 [3,611, 13,988] |
| late_underage_share_phi | 0.3 | 349,404 | 787 [-23, 1,597] | not distinguishable from 0 (95% CI spans 0) | 2,198 [891, 3,504] | 5,891 [2,114, 9,667] |
| markdown_pct | 0.1 | 367,502 | 645 [-401, 1,691] | not distinguishable from 0 (95% CI spans 0) | 1,252 [-619, 3,124] | 7,452 [3,867, 11,036] |
| markdown_pct | 0.2 | 349,404 | 736 [-110, 1,581] | not distinguishable from 0 (95% CI spans 0) | 2,198 [891, 3,504] | 8,799 [3,611, 13,988] |
| markdown_pct | 0.3 | 319,266 | 93 [-572, 758] | not distinguishable from 0 (95% CI spans 0) | 923 [-1,572, 3,418] | 10,265 [4,634, 15,895] |
| markdown_pct | 0.4 | 275,721 | 171 [-207, 548] | not distinguishable from 0 (95% CI spans 0) | 1,308 [-37, 2,653] | 10,699 [5,652, 15,747] |
| markdown_pct | 0.5 | 220,125 | 380 [-137, 896] | not distinguishable from 0 (95% CI spans 0) | 1,611 [-9, 3,230] | 8,998 [4,317, 13,679] |
| replenishment_budget_frac | 0.0 | 338,130 | 563 [-187, 1,313] | not distinguishable from 0 (95% CI spans 0) | 1,261 [-628, 3,150] | 8,548 [3,759, 13,337] |
| replenishment_budget_frac | 0.06 | 347,969 | 520 [-230, 1,271] | not distinguishable from 0 (95% CI spans 0) | 2,103 [404, 3,802] | 8,413 [3,504, 13,322] |
| replenishment_budget_frac | 0.12 | 349,404 | 736 [-110, 1,581] | not distinguishable from 0 (95% CI spans 0) | 2,198 [891, 3,504] | 8,799 [3,611, 13,988] |
| replenishment_budget_frac | 0.24 | 342,731 | 1,048 [147, 1,949] | higher | 1,637 [17, 3,258] | 7,372 [2,661, 12,082] |
| store_ship_lead_weeks | 1.0 | 361,394 | 429 [-19, 877] | not distinguishable from 0 (95% CI spans 0) | 1,242 [-406, 2,890] | 7,817 [3,842, 11,791] |
| store_ship_lead_weeks | 2.0 | 349,404 | 736 [-110, 1,581] | not distinguishable from 0 (95% CI spans 0) | 2,198 [891, 3,504] | 8,801 [3,612, 13,990] |
| store_ship_lead_weeks | 3.0 | 329,532 | 1,719 [1,072, 2,367] | higher | 2,437 [233, 4,641] | 12,581 [4,298, 20,865] |
| store_ship_lead_weeks | 4.0 | 313,136 | 1,921 [1,372, 2,470] | higher | 3,427 [40, 6,814] | 17,113 [6,564, 27,661] |
| wholesale_share_mean | 0.0 | 368,290 | 1,612 [535, 2,689] | higher | 3,164 [1,368, 4,960] | 10,980 [4,536, 17,424] |
| wholesale_share_mean | 0.05 | 357,349 | 1,217 [463, 1,970] | higher | 1,439 [-379, 3,257] | 10,563 [4,389, 16,737] |
| wholesale_share_mean | 0.11 | 348,354 | 319 [-305, 943] | not distinguishable from 0 (95% CI spans 0) | 2,667 [1,431, 3,903] | 8,906 [4,384, 13,428] |
| wholesale_share_mean | 0.2 | 336,367 | 994 [251, 1,736] | higher | 1,589 [152, 3,027] | 8,739 [4,731, 12,747] |

Full table: `reports/sensitivity_analysis.csv`.

## 6. Size-curve study (consequence of incorrect size distributions)

| Scenario | Policy | Size curve | Net contribution EUR [95% CI] | Fill rate | Ending inv. |
|---|---|---|---|---|---|
| incorrect_size_assumption | C forecast | global | 325,767 [307,874, 343,659] | 0.859 | 3,002 |
| incorrect_size_assumption | C forecast | local_raw | 323,012 [305,261, 340,762] | 0.856 | 3,018 |
| incorrect_size_assumption | C forecast | local_smoothed | 327,893 [309,775, 346,011] | 0.861 | 2,981 |
| incorrect_size_assumption | D MILP | global | 326,272 [308,622, 343,922] | 0.859 | 2,998 |
| incorrect_size_assumption | D MILP | local_raw | 324,029 [306,231, 341,828] | 0.857 | 3,009 |
| incorrect_size_assumption | D MILP | local_smoothed | 328,652 [310,330, 346,973] | 0.862 | 2,975 |
| normal | C forecast | global | 345,091 [326,058, 364,124] | 0.892 | 2,773 |
| normal | C forecast | local_raw | 343,184 [326,424, 359,944] | 0.891 | 2,768 |
| normal | C forecast | local_smoothed | 349,404 [331,782, 367,025] | 0.899 | 2,714 |
| normal | D MILP | global | 345,244 [327,100, 363,389] | 0.892 | 2,773 |
| normal | D MILP | local_raw | 343,904 [327,529, 360,278] | 0.892 | 2,763 |
| normal | D MILP | local_smoothed | 350,140 [332,562, 367,717] | 0.899 | 2,710 |

## 7. Where the optimiser does poorly or is assumption-sensitive

- **Free-push ablation.** Letting the MILP also decide how much stock to keep in the warehouse (D-free) changes mean net contribution by -7,186 [-8,312, -6,059] EUR versus the placement-only model D (worse than D; higher; 95% CI excludes 0 for D minus D-free). The model's expected-cost objective treats un-pushed stock as costless, whereas in the simulator warehouse stock reaches stores only after a 2-week lead time; the optimiser therefore holds back too much. This is a *model-misspecification* failure, not a solver failure (the MILP is solved to proven optimality).
- D beats C with CI excluding 0 at: forecast_bias=0.7; forecast_bias=1.15; forecast_bias=1.3; goodwill_rate=0.3; holding_rate_weekly=0.003; dc_reserve_frac=0.55; dc_reserve_frac=0.7; wholesale_share_mean=0.0; wholesale_share_mean=0.05; wholesale_share_mean=0.2; demand_volatility_alpha=0.1; store_ship_lead_weeks=3.0; store_ship_lead_weeks=4.0; replenishment_budget_frac=0.24.
- **Forecast bias** (planner level multiplier) D - C by bias: 0.7: 980, 0.85: 507, 1: 736, 1.15: 1,148, 1.3: 1,484. Both policies depend on the same forecast; a biased forecast hurts the optimiser's quantile logic and the proportional rule alike.

## 8. Limitations

- Synthetic world: demand, elasticities, costs, store behaviour and forecast errors are all assumptions chosen by the author; results show how the policies behave **in this simulator**, not in a real business.
- One simulator family generates both history and the planning season, so forecast quality is optimistic relative to real retail.
- The replenishment engine is identical for all policies; conclusions about allocation do not transfer to other replenishment rules without re-running.
- Economic parameters (margins, goodwill, salvage, holding) are assumptions; see sensitivity table.
- Allocation efficiency and fill rate are computed from simulated latent demand, which is unobservable in reality.
