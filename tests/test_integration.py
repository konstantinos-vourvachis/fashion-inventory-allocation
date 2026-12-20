import json

import pytest

from src.config import load_config
from src.evaluation.pipeline import run_pipeline

pytestmark = pytest.mark.slow


def test_full_workflow_small(tmp_path):
    cfg = load_config("configs/ci_small.yaml")
    res = run_pipeline(
        cfg,
        tmp_path,
        eval_seeds=[5000, 5001],
        scen_names=["normal", "limited_inventory"],
        do_sensitivity=False,
        do_size=False,
        fig=False,
        tag="integration-test",
    )
    for f in [
        "metrics.json",
        "allocation_plan.csv",
        "size_curves.csv",
        "colour_curves.csv",
        "replenishment_schedule.csv",
        "policy_comparison.csv",
        "simulation_results.csv",
        "solver_results.csv",
        "run_manifest.json",
        "evaluation_report.md",
        "business_recommendations.md",
    ]:
        assert (tmp_path / f).exists(), f
    m = json.loads((tmp_path / "metrics.json").read_text())
    assert "DISCLOSURE" in m and m["design"]["n_eval_seeds"] == 2
    sim = res["sim"]
    assert len(sim) == 2 * 2 * 5
    assert (sim.net_contribution.notna()).all()
    sol = res["solver"]
    assert set(sol.status) <= {"OPTIMAL", "FEASIBLE"}
    assert (sol.proven_optimal == (sol.status == "OPTIMAL")).all()
    plan = __import__("pandas").read_csv(tmp_path / "allocation_plan.csv")
    assert (plan.groupby("strategy").units.sum() == 10_000).all()  # whole buy accounted for in every strategy
    man = json.loads((tmp_path / "run_manifest.json").read_text())
    assert man["n_simulation_runs"] == 20 and "git" in man
