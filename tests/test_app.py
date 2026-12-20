"""Headless dashboard tests (Streamlit AppTest). Marked slow: each run optimises and simulates."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")

pytestmark = pytest.mark.slow


def _metric(at, name):
    return at.dataframe[0].value


def test_app_runs_and_scenario_change_reruns_optimisation():
    at = AppTest.from_file(APP, default_timeout=300).run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("SIMULATED" in w.value for w in at.warning)
    base = at.dataframe[0].value.copy()
    # change demand assumptions (true demand +20%, planner believes it) and rerun
    sliders = {s.label: s for s in at.sidebar.slider}
    sliders["True demand vs expectation"].set_value(1.2)
    sliders["Planner forecast adjustment"].set_value(1.2)
    sliders["Monte Carlo demand draws"].set_value(2)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    changed = at.dataframe[0].value
    assert not base.equals(changed)  # results respond to the user's assumptions


def test_dashboard_logic_infeasible_is_reported_not_raised():
    from src.evaluation.dashboard_logic import run_dashboard_scenario

    res = run_dashboard_scenario(seed=42, n_draws=1, total_units=300)
    assert "error" in res or len(res["metrics"]) > 0
