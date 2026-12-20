"""Small deterministic simulation for CI: run twice, require bit-identical results and basic sanity."""

from __future__ import annotations

import hashlib
import sys
import tempfile
from pathlib import Path

import pandas as pd

from src.config import load_config
from src.evaluation.pipeline import run_pipeline


def run_once(out: Path):
    cfg = load_config("configs/ci_small.yaml")
    res = run_pipeline(
        cfg,
        out,
        eval_seeds=[5000, 5001, 5002],
        scen_names=["normal", "extended_lead_time"],
        do_sensitivity=False,
        do_size=False,
        fig=False,
        tag="ci-small",
    )
    return res


def digest(df: pd.DataFrame) -> str:
    return hashlib.sha256(pd.util.hash_pandas_object(df.round(6), index=False).values.tobytes()).hexdigest()


def main():
    with tempfile.TemporaryDirectory() as t1, tempfile.TemporaryDirectory() as t2:
        a, b = run_once(Path(t1)), run_once(Path(t2))
        cols = [c for c in a["sim"].columns]
        da, db = digest(a["sim"][cols]), digest(b["sim"][cols])
        print("run 1 digest", da)
        print("run 2 digest", db)
        if da != db:
            sys.exit("NOT DETERMINISTIC: two identical runs differ")
        sim = a["sim"]
        assert (sim.fill_rate.between(0, 1)).all() and (sim.stockout_rate.between(0, 1)).all()
        assert set(a["solver"].status) <= {"OPTIMAL", "FEASIBLE"}
        nrm = sim[sim.scenario == "normal"].groupby("policy").net_contribution.mean().round(0)
        print(nrm.to_string())
        print("CI small simulation OK:", len(sim), "runs, deterministic")


if __name__ == "__main__":
    main()
