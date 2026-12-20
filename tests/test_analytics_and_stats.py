import numpy as np

from src.analytics import classification, profiles
from src.analytics.curves import size_mismatch_consequence, tvd
from src.data.store import connect, run_sql
from src.evaluation.stats import mean_ci, paired_diff


def test_size_curves_valid_and_smoothing_helps(world, fc):
    st = world.truth.size_share()
    ns = fc.size_share.shape[1]
    cat = np.arange(ns) * 5 // ns
    for mode in ["global", "local_raw", "local_smoothed"]:
        assert np.allclose(fc.curves[mode].sum(-1), 1.0)
    err = {
        m: np.mean([tvd(fc.curves[m][l, s], st[l, cat[s]]) for l in range(6) for s in range(ns)])
        for m in ["global", "local_raw", "local_smoothed"]
    }
    assert err["local_smoothed"] < err["local_raw"] and err["local_smoothed"] < err["global"]


def test_wrong_size_curve_hurts_fill_rate():
    true = np.array([0.05, 0.15, 0.30, 0.30, 0.20])
    wrong = np.array([0.20, 0.30, 0.30, 0.15, 0.05])
    good = size_mismatch_consequence(true, true, 400)
    bad = size_mismatch_consequence(true, wrong, 400)
    assert bad["fill_rate"] < good["fill_rate"] and bad["excess_share"] > good["excess_share"]


def test_sql_abc_matches_pandas(world, cfg):
    pub = world.public
    abc = classification.abc_xyz(pub, cfg.econ.planner_elasticity)
    h = pub.history[pub.history.season == -1]
    rev = (h.units_sold * h.net_price).groupby(pub.catalog.product_id.to_numpy()[h.sku_idx]).sum().sort_values(ascending=False)
    assert abs(abc.revenue.sum() - rev.sum()) < 1e-6
    assert set(abc.abc_class) <= {"A", "B", "C"} and abc.abc_class.iloc[0] == "A"
    assert set(abc.xyz_class.dropna()) <= {"X", "Y", "Z"}
    con = connect(pub)
    assert run_sql(con, "sell_through_style").sell_through.between(0, 1.0001).all()


def test_clustering_and_profiles(world):
    pr = profiles.store_profiles(world.public)
    assert len(pr) == 6 and np.isclose(pr.filter(like="mix_").sum(axis=1), 1).all()
    cl = profiles.cluster_stores(pr)
    assert cl.cluster.nunique() >= 2


def test_paired_ci_known_values():
    a = np.array([10.0, 12, 11, 13, 12, 14])
    b = a - np.array([1.0, 2, 1.5, 2.5, 1, 2])
    r = paired_diff(a, b)
    assert abs(r["mean_diff"] - 1.666666) < 1e-3 and r["ci_lo"] > 0 and r["p_value"] < 0.01
    m, lo, hi = mean_ci(np.arange(100.0))
    assert lo < m < hi
