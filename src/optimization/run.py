"""CLI: solve and compare the four allocation strategies for one simulated world.

python -m src.optimization.run --seed 42 [--config configs/default.yaml] [--out reports/optimization_demo.csv]
"""

from __future__ import annotations

import argparse

import pandas as pd

from src.config import load_config
from src.data.generator import generate_world
from src.evaluation.runner import POLICY_LABEL, make_plans
from src.optimization.problem import InfeasibleAllocationError, validate_plan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    cfg = load_config(a.config)
    world = generate_world(a.seed, cfg)
    try:
        fc, prob, plans, solves = make_plans(
            world.public, cfg, ["A_equal", "B_history", "C_forecast", "D_optimized", "D_free_push"]
        )
    except InfeasibleAllocationError as e:
        raise SystemExit(f"INFEASIBLE: {e}") from e
    print(
        f"world seed {a.seed}: {world.public.initial_supply.sum()} units bought, {world.public.wholesale_res.sum()} reserved for wholesale, "
        f"{prob.U.sum()} pushable now, forecast alpha={fc.alpha:.3f}"
    )
    rows = []
    for pol, X in plans.items():
        rows.append(
            {
                "strategy": POLICY_LABEL[pol],
                "units_allocated": int(X.sum()),
                "kept_in_dc": int(prob.A.sum() - X.sum()),
                "violations": len(validate_plan(prob, X)),
                **{f"loc_{i}": int(v) for i, v in enumerate(X.sum(0))},
            }
        )
    print(pd.DataFrame(rows).to_string(index=False))
    for pol, r in solves:
        print(
            f"[{pol}] status={r.status} proven_optimal={r.proven_optimal} objective={r.objective:,.1f} bound={r.best_bound:,.1f} "
            f"gap={r.gap:.2e} runtime={r.runtime_s:.2f}s vars={r.n_vars} ints={r.n_int} cons={r.n_cons} {r.note}"
        )
    if a.out:
        pd.DataFrame(rows).to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
