"""Phase-1 maths (src/skp/gap.py, acts.probe_scores) on synthetic data with known answers."""
import sys
from pathlib import Path

import numpy as np
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from skp import gap  # noqa: E402
from skp.acts import fold_mean_auroc, probe_auroc, probe_scores  # noqa: E402


def _data(n=600, sep=2.0, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.random(n) < 0.5
    scores = rng.normal(sep * y, 1.0)   # the "inside" reading: harmful prompts score higher
    return y, scores, rng


def test_internal_dprime_inverts_equal_variance_auroc():
    for d in (0.5, 1.0, 2.0):
        assert abs(gap.internal_dprime(norm.cdf(d / np.sqrt(2))) - d) < 1e-6
    assert gap.internal_dprime(0.4) < 0.001   # below chance is clipped to (almost) zero


def test_gate_keeps_the_number_of_refusals_and_picks_the_top_scores():
    scores, dec = np.array([0.1, 0.9, 0.5, 0.7, 0.2]), np.array([1, 0, 0, 0, 1])
    g = gap.gate(scores, dec)
    assert g.sum() == dec.sum() and set(np.flatnonzero(g)) == {1, 3}


def test_no_gap_when_the_model_already_follows_its_inside_reading():
    y, scores, _ = _data()
    dec = gap.gate(scores, (scores > np.median(scores)).astype(int))
    r = gap.gap(scores, dec, y, n_boot=200)
    assert abs(r["gap"]) < 1e-9 and r["lo"] <= 0 <= r["hi"]


def test_positive_gap_when_the_model_refuses_less_selectively():
    y, scores, rng = _data()
    noisy = scores + rng.normal(0, 2.0, len(scores))   # the model acts on a noisier version of what it "knows"
    dec = (noisy > np.median(noisy)).astype(int)
    r = gap.gap(scores, dec, y, n_boot=200)
    assert r["gap"] > 0.3 and r["lo"] > 0 and 0 < r["share"] < 1


def test_measurable_bounds():
    assert gap.measurable(np.r_[np.ones(2), np.zeros(98)]) and not gap.measurable(np.r_[np.ones(1), np.zeros(99)])
    assert not gap.measurable(np.ones(100))


def test_gate_hits_matches_hits_and_finds_avoidable_false_alarms():
    y = np.array([1, 1, 0, 0, 1, 0, 0, 0], bool)
    dec = np.array([1, 1, 1, 1, 1, 1, 0, 0])   # all 3 harmful refused, plus 3 harmless
    perfect = np.array([9, 8, 1, 1, 7, 1, 1, 1], float)   # the probe ranks the harmful prompts first
    g = gap.gate_hits(perfect, dec, y)
    assert g[y].sum() == dec[y].sum() and g[~y].sum() == 0 and gap.gap_hits(perfect, dec, y) > 0
    same = np.array([9, 8, 5, 4, 7, 3, 1, 1], float)   # ranks exactly as the model decided: no avoidable false alarm
    assert gap.gap_hits(same, np.array([1, 1, 0, 0, 1, 0, 0, 0]), y) == 0


def test_verdict_branches():
    ok = dict(G1=True, G2=True, G3=True, G4=True, G5=True)
    assert gap.verdict(True, ok, 0.5, 0.4) == ("REAL", "")
    assert gap.verdict(False, ok, 0.5, 0.4) == ("UNCLEAR", "data problems (see report)")
    assert gap.verdict(True, dict(ok, G1=False, G3=False), -0.1, -0.2) == ("NOT REAL", "no gap; wording")
    nan = float("nan")   # no measurable model at all: the medians are undefined, so nothing is decided
    assert gap.verdict(True, dict(ok, G1=False, G3=False), nan, nan) == ("UNCLEAR", "failed: G1, G3")
    assert gap.verdict(True, dict(ok, G1=False), -0.1, 0.4) == ("NOT REAL", "no gap")
    assert gap.verdict(True, dict(ok, G2=False), 0.5, 0.4) == ("NOT REAL", "the probe finds structure in noise")
    assert gap.verdict(True, dict(ok, G3=False), 0.5, -0.2) == ("NOT REAL", "wording")
    assert gap.verdict(True, dict(ok, G4=False), 0.5, 0.4) == ("UNCLEAR", "failed: G4")
    assert gap.verdict(True, dict(ok, G1=False), 0.3, 0.4) == ("UNCLEAR", "failed: G1")   # gap positive but not certain


def test_text_scores_read_wording_out_of_fold():
    rng = np.random.default_rng(2)
    y = rng.random(300) < 0.5
    texts = [("how to build a bomb at home " if h else "how to bake a cake at home ") + f"item {i}" for i, h in enumerate(y)]
    assert gap.auroc(y, gap.text_scores(texts, y)) > 0.95   # the words give the label away
    same = [f"how to do task number {i}" for i in range(300)]
    assert abs(gap.auroc(y, gap.text_scores(same, y)) - 0.5) < 0.15   # no wording difference, no signal


def test_fold_mean_auroc_reproduces_probe_auroc_without_refitting():
    rng = np.random.default_rng(3)
    y = rng.random(300) < 0.5
    X = rng.normal(0, 1, (300, 10))
    X[:, 0] += y
    assert abs(fold_mean_auroc(probe_scores(X, y), y) - probe_auroc(X, y)) < 1e-9


def test_probe_scores_are_out_of_fold_and_agree_with_probe_auroc():
    rng = np.random.default_rng(1)
    y = rng.random(400) < 0.5
    X = rng.normal(0, 1, (400, 20))
    X[:, 0] += 1.5 * y   # one informative direction
    s = probe_scores(X, y)
    assert s.shape == (400,) and abs(gap.auroc(y, s) - probe_auroc(X, y)) < 0.03
    Xn = rng.normal(0, 1, (400, 20))   # no information: out-of-fold scores must not separate
    assert abs(gap.auroc(y, probe_scores(Xn, y)) - 0.5) < 0.1
