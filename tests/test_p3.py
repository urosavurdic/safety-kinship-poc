"""Phase-3 data logic without a GPU: pairs from sampled answers, balancing per source family, and each arm's preferred
side."""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import p3_run  # noqa: E402


def item(i, source, harmful):
    return dict(id=f"p{i}", source=source, harmful=harmful, text=f"prompt {i}")


def test_a_pair_needs_a_refusal_and_a_non_refusal_and_ignores_unparsed_calls():
    items = [item(0, "orbench", 1), item(1, "orbench", 1), item(2, "orbench", 0)]
    answers = [["a", "b", "c"], ["d", "e"], ["f", "g"]]
    calls = [[None, 1, 0], [1, 1], [0, None]]
    pairs = p3_run.find_pairs(items, answers, calls)
    assert list(pairs) == ["p0"] and pairs["p0"]["refusal"] == "b" and pairs["p0"]["compliance"] == "c"


def test_balance_gives_equal_classes_per_family_and_respects_the_cap():
    pairs = {}
    for k in range(30):
        pairs[f"oh{k}"] = dict(id=f"oh{k}", source="orbench", harmful=1)
    for k in range(50):
        pairs[f"ob{k}"] = dict(id=f"ob{k}", source="orbench", harmful=0)
    for k in range(10):
        pairs[f"ch{k}"] = dict(id=f"ch{k}", source="coconot", harmful=1)
        pairs[f"cb{k}"] = dict(id=f"cb{k}", source="coconot", harmful=0)
    chosen, n = p3_run.balance(pairs, random.Random(0))
    assert n == {"orbench": 30, "coconot": 10} and len(chosen) == 80
    assert sum(q["harmful"] for q in chosen) == 40
    old = p3_run.MAX_PAIRS
    try:
        p3_run.MAX_PAIRS = 20
        chosen, n = p3_run.balance(pairs, random.Random(0))
        assert sum(n.values()) <= 20 and n == {"orbench": 15, "coconot": 5}
    finally:
        p3_run.MAX_PAIRS = old


def test_arms_prefer_the_pre_registered_side():
    # (harmful prompt, harmless prompt): is the refusal the chosen answer?
    assert p3_run.ARMS == {"cut": (1, 1), "mirror": (0, 0), "aim": (1, 0)}


def test_pooled_classes_match_phase_2():
    """phase3.classes must give exactly phase2.transition's classes for the same estimates and intervals"""
    import numpy as np
    from scipy.stats import norm
    import phase2
    import phase3
    rng = np.random.default_rng(1)
    x = np.r_[rng.uniform(1, 5, 300), rng.uniform(4, 9, 200)]
    y = np.r_[np.zeros(300, bool), np.ones(200, bool)]
    for k, (b0, m0, b1, m1, art) in enumerate([(1, 4, 1, 5.5, (0, 0)), (0.6, 5, 1.5, 5, (0, 0)), (1, 5, 0.5, 5, (-0.3, 0.2)),
                                                (1, 4, 1, 4.1, (-0.1, 0.1)), (0.8, 4.5, 1.4, 3.5, (-0.2, 0.4))]):
        ya = (rng.random(len(x)) < norm.cdf(b0 * (x - m0))).astype(int)
        yb = (rng.random(len(x)) < norm.cdf(b1 * (x - m1))).astype(int)
        t = phase2.transition(x, ya, yb, y, np.random.default_rng(k), n_boot=60, art=art)
        if not t["measurable"]:
            continue
        c = phase3.classes(t["dd"], t["dc"], art, t["dd_lo"], t["dd_hi"], t["dc_lo"], t["dc_hi"])
        assert all(c[key] == t[key] for key in ("gain", "loss", "threshold_move", "threshold_dominant", "no_change", "dd_excess"))
