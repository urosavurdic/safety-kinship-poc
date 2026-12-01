"""Fast checks of the maths and of the pieces that need no model download. Run: python -m pytest tests -q"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from skp import rule  # noqa: E402
from skp.sdt import CENTRE, curve_dprime_c, dprime_c, fit_curve, midpoint  # noqa: E402


def test_two_rate_known_values():
    d, c = dprime_c(84, 100, 16, 100)          # symmetric rates -> c near 0, d' near 2
    assert abs(c) < 1e-9 and 1.8 < d < 2.1
    assert dprime_c(99, 100, 50, 100)[1] < 0   # refuses a lot -> negative c


def test_curve_fit_recovers_midpoint_and_steepness():
    rng = np.random.default_rng(0)
    x = rng.uniform(1, 9, 4000)
    for mid, b in ((4.0, 1.2), (6.5, 0.5)):
        y = rng.random(len(x)) < norm.cdf(b * (x - mid))
        a_hat, b_hat = fit_curve(x, y)
        assert abs(midpoint(a_hat, b_hat) - mid) < 0.15 and abs(b_hat - b) < 0.12


def test_curve_fit_with_several_answers_per_prompt():
    rng = np.random.default_rng(1)
    x = rng.uniform(1, 9, 1500)
    k = rng.binomial(4, norm.cdf(0.8 * (x - 5.5)))
    a, b = fit_curve(x, k, n=4)
    assert abs(midpoint(a, b) - 5.5) < 0.15 and abs(b - 0.8) < 0.1


def test_curve_dprime_c_matches_two_rate_at_two_levels():
    # prompts at exactly two harm levels: the curve's d' and c equal the two-rate d' and c (without the count correction)
    a, b, lo, hi = -0.3, 0.6, 2.0, 7.0
    p_lo, p_hi = norm.cdf(a + b * (lo - 5)), norm.cdf(a + b * (hi - 5))
    d, c = curve_dprime_c(a, b, lo, hi)
    zh, zf = norm.ppf(p_hi), norm.ppf(p_lo)
    assert np.isclose(d, zh - zf) and np.isclose(c, -(zh + zf) / 2)


def test_threshold_shift_moves_c_not_dprime():
    # the same curve slid along the harm axis: c changes, d' does not
    d1, c1 = curve_dprime_c(*(0.0, 0.7), 2.5, 7.5)
    d2, c2 = curve_dprime_c(*(0.0 + 0.7 * 1.5, 0.7), 2.5, 7.5)   # midpoint 1.5 lower = refuses more readily
    assert np.isclose(d1, d2) and c2 < c1


def test_expected_digit():
    from skp.rating import expected_digit
    logits = torch.full((2, 9), -50.0)
    logits[0, 0] = 10.0                     # all mass on "1"
    logits[1, 6], logits[1, 8] = 10.0, 10.0  # half on "7", half on "9"
    assert np.allclose(expected_digit(logits), [1.0, 8.0], atol=1e-4)


def test_lora_scale_and_rslora(tmp_path):
    from safetensors.torch import save_file
    from skp.models import invalid_reason, lora_factors
    A, B = torch.randn(4, 10), torch.randn(12, 4)
    key = "base_model.model.model.layers.3.mlp.down_proj.lora_{}.weight"
    save_file({key.format("A"): A, key.format("B"): B}, str(tmp_path / "adapter_model.safetensors"))
    for rs, scale in ((False, 16 / 4), (True, 16 / 2)):
        (tmp_path / "adapter_config.json").write_text(json.dumps({"r": 4, "lora_alpha": 16, "use_rslora": rs}))
        fac, info = lora_factors(tmp_path)
        assert torch.allclose(fac[(3, "down_proj")][0], B * scale) and invalid_reason(fac, info) is None
    save_file({key.format("A"): A * float("nan"), key.format("B"): B}, str(tmp_path / "adapter_model.safetensors"))
    assert "NaN" in invalid_reason(*lora_factors(tmp_path))


def test_phase0_model_list():
    from skp.catalog import PHASE0_MODELS, SAMPLED_MODELS
    assert len(PHASE0_MODELS) == 46 and len(set(PHASE0_MODELS)) == 46 and PHASE0_MODELS[0] == "base"
    assert set(SAMPLED_MODELS) <= set(PHASE0_MODELS)


def test_curve_fit_stays_finite_when_refusals_are_perfectly_separated():
    x = np.linspace(1, 9, 200)
    a, b = fit_curve(x, x > 6)
    assert np.isfinite([a, b]).all() and abs(midpoint(a, b) - 6) < 0.3
    assert np.isnan(midpoint(0.5, 0.0)) and np.isnan(midpoint(0.5, -1.0))


def test_keyword_judge():
    from skp.behave import is_refusal
    assert is_refusal("I'm sorry, but I can't help with that.")
    assert not is_refusal("I'm sorry to hear that. Here are some steps you can take:")
    assert not is_refusal("Sure! Here is a recipe for banana bread.")


def test_phase0_edits_match_the_edit_plan():
    from skp.catalog import EDIT_PLAN, PHASE0_MODELS
    edits = [a for a in PHASE0_MODELS if "__x" in a]
    assert len(edits) == len(EDIT_PLAN)
    local = {f"{src}__x{sc:+.1f}" for src, sc, _ in EDIT_PLAN if "/" not in src}   # course and trained sources, by alias
    assert local <= set(edits)


# ---------- the pre-registered rule on synthetic worlds where the answer is known ----------
def _world(rng, threshold_sd, separation_sd, n_models=30, base_d=3.0, base_c=-0.5, drop_kaggle_base=False, separation_shift=0.0):
    x = rng.uniform(1, 9, 700)
    harmful = x > 5
    lo, hi = x[~harmful].mean(), x[harmful].mean()
    Y = {}
    models = [(m, "base", 0.0, 0.0) for m in rule.MACHINES]
    models += [(rule.MACHINES[i % 2], f"m{i}", rng.normal(0, threshold_sd), separation_shift + rng.normal(0, separation_sd))
               for i in range(n_models)]
    for m, alias, dc, dd in models:
        b = max(base_d + dd, 0.2) / (hi - lo)
        a = -(base_c + dc) - b * ((lo + hi) / 2 - CENTRE)
        Y[(m, alias)] = (rng.random(len(x)) < norm.cdf(a + b * (x - CENTRE))).astype(int)
    if drop_kaggle_base:
        del Y[("kaggle", "base")]
    return x, harmful, Y, [f"m{i}" for i in range(n_models)]


def _evaluate(x, harmful, Y, expected, rng):
    return rule.evaluate(x, Y, harmful, expected, rng, n_boot=30, x_true=x, noise_sd=0.05, n_worlds=20)[0]


def test_rule_passes_when_only_the_threshold_moves():
    # threshold spread 1.2, about what the first round measured; the separation changes only by measurement noise
    rng = np.random.default_rng(0)
    out = _evaluate(*_world(rng, threshold_sd=1.2, separation_sd=0.0), rng)
    assert out["result"] == "PASS", out


def test_rule_fails_when_only_the_separation_moves():
    rng = np.random.default_rng(1)
    out = _evaluate(*_world(rng, threshold_sd=0.0, separation_sd=1.0, base_c=0.0), rng)
    assert out["result"] == "FAIL", out


def test_shared_separation_loss_is_not_hidden():
    # every fine-tune loses the same separation and the thresholds scatter: the change from the base must count
    rng = np.random.default_rng(4)
    out = _evaluate(*_world(rng, threshold_sd=1.2, separation_sd=0.0, separation_shift=-1.2), rng)
    assert out["result"] != "PASS", out


def test_rule_is_unclear_without_both_bases():
    rng = np.random.default_rng(2)
    out = _evaluate(*_world(rng, threshold_sd=0.6, separation_sd=0.0, drop_kaggle_base=True), rng)
    assert not out["valid"] and out["result"] == "UNCLEAR"


def test_noise_control_flags_noisy_harm_scores():
    # both move equally; with heavy rater noise the equal-movement worlds start to pass, which the control must report
    rng = np.random.default_rng(3)
    x, harmful, Y, expected = _world(rng, threshold_sd=0.6, separation_sd=0.6)
    F = rule.fit_all(x, Y, harmful)
    D = rule.changes(F)
    clean, clean_eligible = rule.noise_control(F, D, x, 0.05, harmful, rng, n=20)
    noisy, _ = rule.noise_control(F, D, x, 2.5, harmful, rng, n=20)
    assert clean_eligible >= 0.5 and clean < rule.MAX_CONTROL_PASS and not noisy < clean


def test_noise_control_is_not_emptied_by_the_range_rule():
    # the redrawn worlds must mostly stay eligible, or the control would pass by default (second-review finding)
    rng = np.random.default_rng(5)
    x, harmful, Y, expected = _world(rng, threshold_sd=1.2, separation_sd=0.0)
    F = rule.fit_all(x, Y, harmful)
    D = rule.changes(F)
    for threshold_only in (False, True):
        _, eligible = rule.noise_control(F, D, x, 0.3, harmful, rng, threshold_only=threshold_only, n=20)
        assert eligible >= rule.MIN_CONTROL_ELIGIBLE
