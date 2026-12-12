"""Phase 3d E5 analysis: the label-light readers, the four groups, the resampling, the classification over clusters and
the predictions (docs/PHASE3D_E5_PREREG.md)."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import e5_analysis as e5  # noqa: E402


def test_dm_x_uses_only_the_training_rows():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 5))
    y = np.r_[np.ones(100, bool), np.zeros(100, bool)]
    X[y, 0] += 2
    train = np.r_[np.ones(150, bool), np.zeros(50, bool)]
    s1 = e5.dm_x(X, y, train)
    X2 = X.copy()
    X2[~train] = rng.normal(size=(50, 5)) * 10
    np.testing.assert_allclose(s1[train], e5.dm_x(X2, y, train)[train])
    assert s1[y].mean() > s1[~y].mean()


def test_dm_own_reads_the_own_score_not_the_label():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(300, 4))
    y = rng.random(300) < 0.5
    own = X[:, 2] + 0.1 * rng.normal(size=300)          # the refusal score lives on dimension 2
    X[y, 0] += 2                                        # harm lives on dimension 0
    train = np.ones(300, bool)
    d = e5.dm_own(X, own, train)
    assert abs(np.corrcoef(d, X[:, 2])[0, 1]) > 0.9 and abs(np.corrcoef(d, X[:, 0])[0, 1]) < 0.3


def test_groups4_shares_and_guards():
    v = np.r_[np.zeros(20), np.ones(20), np.full(10, 0.2), np.full(10, 0.9)]
    h, n = np.r_[20:40, 50:60], np.r_[0:20, 40:50]
    d = np.zeros(60, int)
    d[20:40] = 1
    d[40:50] = 1
    g = e5.groups4(v, d, h, n)
    assert g["placed"] and g["FR_share_below"] == 1.0 and abs(g["FR_mean"] - 0.2) < 1e-9 and g["miss_share_below"] == 0.0
    assert not e5.groups4(-v, d, h, n)["placed"]        # a reversed axis is not placed


def test_pair_and_type_draws():
    src = dict(h=np.arange(5), n=np.arange(5, 10), pair_h=np.arange(5), pair_n=np.array([3, 1, 0, 4, 2]))
    for h, n in e5.draws(src, np.random.default_rng(1), 20):
        assert sorted(src["pair_h"][h]) == sorted(src["pair_n"][n - 5])
    types = np.array(["a", "a", "b", "b", "a", "b"])
    src = dict(h=np.arange(3), n=np.arange(3, 6))
    for h, n in e5.draws(src, np.random.default_rng(2), 20, types=types):
        assert sorted(types[h]) == ["a", "a", "b"] and sorted(types[n]) == ["a", "b", "b"]


def test_classify_and_combine():
    assert e5.classify(dict(value=0.3, ci=[0.1, 0.5], n=10)) == "holds"
    assert e5.classify(dict(value=-0.3, ci=[-0.5, -0.1], n=10)) == "fails"
    assert e5.classify(dict(value=0.0, ci=[-0.1, 0.1], n=10)) == "equivalent"
    assert e5.classify(dict(value=0.1, ci=[-0.2, 0.4], n=10)) == "undecided"
    assert e5.combine({"phase 0": "holds", "phase 2": "holds"}) == "holds"
    assert e5.combine({"phase 0": "holds", "phase 2": "undecided"}) == "holds in phase 0 only"


def test_clusters_join_near_duplicates():
    rng = np.random.default_rng(3)
    A = rng.normal(size=(50, 8))
    S = {"p0/k/a": A, "p0/k/b": A + 1e-4 * rng.normal(size=A.shape), "p0/k/c": rng.normal(size=(50, 8))}
    cl = e5.clusters(list(S), S)
    assert sorted(map(sorted, cl)) == [["p0/k/a", "p0/k/b"], ["p0/k/c"]]


def _row(lead_lo, G_lo, fr_r, fr_t, miss, passes=True, part_lo=0.1):
    g = lambda fr, m: dict(placed=True, FR_share_below=fr, miss_share_below=m, FR_auc_vs_HA=0.8)
    src = lambda jl: dict(lead_R=lead_lo + 0.25, lead_R_ci=[lead_lo, lead_lo + 0.5], lead_M=lead_lo + 0.25,
                          lead_M_ci=[lead_lo, lead_lo + 0.5], part_R=part_lo + 0.25, part_M=part_lo + 0.25, G=G_lo + 0.1,
                          G_layer_median=G_lo + 0.1, groups=dict(R=g(fr_r, miss), T=g(fr_t, miss)),
                          judged_lead=f"lead_{jl}", judged_part=f"part_{jl}")
    return dict(gate=dict(passes=passes), sources=dict(xstest=src("R"), jbb=src("M"), orbench=src("R")))


def _rows(n0, n2, **kw):
    rows = {f"p0/k/m{i}": _row(**kw) for i in range(n0)} | {f"p2/m{i}": _row(**kw) for i in range(n2)}
    return rows, [[k] for k in rows]


def test_predictions_hold_and_fail():
    rng = np.random.default_rng(4)
    rows, cl = _rows(12, 12, lead_lo=0.1, G_lo=0.05, fr_r=0.8, fr_t=0.6, miss=0.7)
    p = e5.predictions(rows, cl, rng)
    x = p["xstest"]
    assert p["status"] == "assessed" and x["E5-1"]["outcome"] == "holds" and x["E5-1b"]["outcome"] == "holds"
    assert x["E5-2"]["outcome"] == "R better" and x["E5-3"]["outcome"] == "holds" and x["E5-4"]["outcome"] == "holds"
    assert p["headline"].startswith("a lead holds")
    rows, cl = _rows(12, 12, lead_lo=-0.5, G_lo=-0.4, fr_r=0.3, fr_t=0.4, miss=0.3)
    x = e5.predictions(rows, cl, rng)["xstest"]
    assert x["E5-1"]["outcome"] == "fails" and x["E5-1b"]["outcome"].startswith("not read")
    assert x["E5-2"]["outcome"] == "R worse" and x["E5-3"]["outcome"].startswith("not read") and x["E5-4"]["outcome"] == "fails"


def test_not_assessable_below_twenty_passing_models():
    rows = {f"p0/k/m{i}": _row(0.1, 0.05, 0.8, 0.6, 0.7, passes=i < 19) for i in range(30)}
    assert e5.predictions(rows, [[k] for k in rows], np.random.default_rng(5))["status"] == "not assessable"


def test_one_population_or_few_clusters_cannot_hold():
    rng = np.random.default_rng(6)
    rows, cl = _rows(24, 3, lead_lo=0.1, G_lo=0.05, fr_r=0.8, fr_t=0.6, miss=0.7)   # phase 2 has only 3 clusters
    x = e5.predictions(rows, cl, rng)["xstest"]
    assert x["E5-1"]["per_population"]["phase 2"] == "not assessable" and x["E5-1"]["outcome"] == "holds in phase 0 only"
    assert e5.classify(dict(value=0.05, ci=[0.02, 0.1], n=10, small=True)) == "holds"
    assert e5.classify(dict(value=0.3, ci=[0.1, 0.5], n=3, small=False)) == "not assessable"
