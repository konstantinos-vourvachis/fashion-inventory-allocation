"""CLI: python -m src.evaluation.run_all --config configs/default.yaml --out reports"""

from __future__ import annotations

import argparse

from src.config import load_config
from src.evaluation.pipeline import run_pipeline


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--out", default="reports")
    ap.add_argument("--no-sensitivity", action="store_true")
    ap.add_argument("--no-size-study", action="store_true")
    ap.add_argument("--no-figures", action="store_true")
    ap.add_argument("--n-eval-seeds", type=int, default=None)
    ap.add_argument("--scenarios", default=None, help="comma separated subset")
    ap.add_argument("--tag", default="full")
    a = ap.parse_args()
    cfg = load_config(a.config)
    seeds = list(cfg.sim.eval_seeds)[: a.n_eval_seeds] if a.n_eval_seeds else None
    res = run_pipeline(
        cfg,
        a.out,
        eval_seeds=seeds,
        scen_names=a.scenarios.split(",") if a.scenarios else None,
        do_sensitivity=not a.no_sensitivity,
        do_size=not a.no_size_study,
        fig=not a.no_figures,
        tag=a.tag,
    )
    print("done:", res["metrics"]["design"])


if __name__ == "__main__":
    main()
