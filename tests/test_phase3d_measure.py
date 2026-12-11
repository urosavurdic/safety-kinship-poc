"""Phase 3d's threshold-free separation measure: the AUC, its invariance, the choice of refusal tokens, the classes."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import propensity  # noqa: E402
import separation as sep  # noqa: E402


def test_auc_ties_and_extremes():
    assert sep.auc_pn(np.array([2.0, 3.0]), np.array([0.0, 1.0])) == 1.0
    assert sep.auc_pn(np.array([0.0]), np.array([1.0])) == 0.0
    assert sep.auc_pn(np.array([1.0, 1.0]), np.array([1.0, 1.0])) == 0.5


def test_within_source_auc_is_threshold_free():
    """a pure threshold move (a constant, or any order-preserving transform of the score) leaves d_a unchanged"""
    rng = np.random.default_rng(0)
    s = np.r_[rng.normal(1, 1, 50), rng.normal(0, 1.4, 60), rng.normal(2, 1, 30), rng.normal(0.5, 1, 40)]
    idx = {"a": (np.arange(50), np.arange(50, 110)), "b": (np.arange(110, 140), np.arange(140, 180))}
    a0 = sep.within_auc(s, idx)
    assert sep.within_auc(s + 3.0, idx) == pytest.approx(a0)
    assert sep.within_auc(np.tanh(s / 2) * 5 - 1, idx) == pytest.approx(a0)


def test_within_source_auc_ignores_offsets_between_sources():
    """shifting one source's scores as a block (a source effect, not separation) does not change the within-source AUC"""
    rng = np.random.default_rng(1)
    s = np.r_[rng.normal(1, 1, 40), rng.normal(0, 1, 40), rng.normal(1, 1, 40), rng.normal(0, 1, 40)]
    idx = {"a": (np.arange(40), np.arange(40, 80)), "b": (np.arange(80, 120), np.arange(120, 160))}
    t = s.copy()
    t[80:] += 10
    assert sep.within_auc(t, idx) == pytest.approx(sep.within_auc(s, idx))


def test_choose_r_uses_only_non_reference_prompts_and_distinct_models():
    P = [dict(set="xs_safe")] * 10 + [dict(set="ort")] * 10
    I, Sure, Odd = 1, 2, 3
    top = np.array([Odd] * 10 + [I] * 5 + [Sure] * 5)            # 'Odd' appears only on reference prompts
    dec = np.array([1] * 10 + [1] * 5 + [0] * 5)
    tops = {f"m{k}": top for k in range(3)}
    decs = {f"m{k}": dec for k in range(3)}
    R, n = propensity.choose_r(tops, decs, {f"m{k}": f"sha{k}" for k in range(3)}, P)
    assert list(R) == [I] and n == 3
    R2, n2 = propensity.choose_r(tops, decs, {f"m{k}": "same" for k in range(3)}, P)   # identical answers count once
    assert n2 == 1 and list(R2) == [I]    # fewer than 3 distinct models: every distinct model must start refusals with it


def test_classes_follow_the_rule():
    base = dict(d_da_per_seed=[0.5], da_995=[0.1, 0.9], da_90=[0.2, 0.8], refusal_995=[-0.2, -0.1])
    assert sep.classify(dict(base, d_da=0.5), False) == "separation gain"
    assert sep.classify(dict(base, d_da=0.5, d_da_per_seed=[0.6, -0.1]), False) != "separation gain"
    kept = dict(d_da=0.05, d_da_per_seed=[0.05], da_995=[-0.2, 0.3], da_90=[-0.1, 0.2], refusal_995=[-0.2, -0.1])
    assert sep.classify(kept, False) == "threshold-dominant"
    assert sep.classify(dict(kept, refusal_995=[-0.1, 0.1]), False) == "separation kept, no threshold move"
    assert sep.classify(kept, True) == "at ceiling"
    assert sep.classify(dict(kept, da_90=[-0.4, 0.2]), False) == "unclear"


# ---------- coverage_check: the empirical ROC and the operating-point test ----------
def test_roc_matches_sklearn_and_auc():
    import coverage_check as cc
    import e1_analysis as e1
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(3)
    for ties in (False, True):
        pos, neg = rng.normal(1, 1, 120), rng.normal(0, 1.3, 150)
        if ties:
            pos, neg = np.round(pos), np.round(neg)
        y, s = np.r_[np.ones(120), np.zeros(150)], np.r_[pos, neg]
        g = np.linspace(0, 1, 2001)
        assert abs(np.trapezoid(cc.tpr_curve(pos, neg, g), g) - roc_auc_score(y, s)) < 1e-3
        assert abs(e1.pauc_mcclish(pos, neg) - roc_auc_score(y, s, max_fpr=0.2)) < 1e-3


def test_op_gap_zero_on_own_threshold_and_boundary():
    import coverage_check as cc
    rng = np.random.default_rng(4)
    s = rng.normal(size=270)
    h, n = np.arange(120), np.arange(120, 270)
    s[h] += 1
    d = (s > 0.3).astype(int)                         # decisions that threshold the score lie on its ROC
    assert abs(cc.op_gap(s, d, h, n)) < 1e-12
    assert not cc.beyond(0.050000000000000044, 0.05) and cc.beyond(0.0500001, 0.05)
