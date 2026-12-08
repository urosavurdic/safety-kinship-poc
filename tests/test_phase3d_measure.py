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
