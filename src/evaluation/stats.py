"""Paired statistics for policy differences across seeds (common random numbers within each seed)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def mean_ci(x, level=0.95):
    x = np.asarray(x, float)
    n = len(x)
    m = x.mean()
    if n < 2:
        return m, np.nan, np.nan
    se = x.std(ddof=1) / np.sqrt(n)
    h = stats.t.ppf(0.5 + level / 2, n - 1) * se
    return m, m - h, m + h


def paired_diff(a, b, level=0.95, n_boot=4000, seed=0):
    """Mean of a-b with t-interval, paired bootstrap percentile interval, and paired t-test p-value."""
    d = np.asarray(a, float) - np.asarray(b, float)
    m, lo, hi = mean_ci(d, level)
    rng = np.random.default_rng(seed)
    boots = rng.choice(d, (n_boot, len(d)), replace=True).mean(1)
    blo, bhi = np.quantile(boots, [(1 - level) / 2, 0.5 + level / 2])
    p = stats.ttest_1samp(d, 0.0).pvalue if len(d) > 1 and d.std() > 0 else np.nan
    return {
        "mean_diff": m,
        "ci_lo": lo,
        "ci_hi": hi,
        "boot_lo": blo,
        "boot_hi": bhi,
        "p_value": p,
        "n": len(d),
        "share_seeds_a_better": float((d > 0).mean()),
    }


def policy_table(sim: pd.DataFrame, metrics: list[str]) -> pd.DataFrame:
    rows = []
    for (scen, pol), g in sim.groupby(["scenario", "policy"]):
        r = {"scenario": scen, "policy": pol, "n_seeds": g.seed.nunique()}
        for m in metrics:
            mu, lo, hi = mean_ci(g[m])
            r[m], r[f"{m}_ci_lo"], r[f"{m}_ci_hi"] = mu, lo, hi
        rows.append(r)
    return pd.DataFrame(rows)


def contrasts(sim: pd.DataFrame, metrics: list[str], pairs: list[tuple[str, str]]) -> pd.DataFrame:
    rows = []
    for scen, g in sim.groupby("scenario"):
        wide = {m: g.pivot(index="seed", columns="policy", values=m) for m in metrics}
        for a, b in pairs:
            for m in metrics:
                if a in wide[m] and b in wide[m]:
                    r = paired_diff(wide[m][a].to_numpy(), wide[m][b].to_numpy())
                    rows.append({"scenario": scen, "policy_a": a, "policy_b": b, "metric": m, **r})
    return pd.DataFrame(rows)
