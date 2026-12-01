"""Fast checks of the maths and of the pieces that need no model download. Run: python -m pytest tests -q"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from skp.sdt import auroc, curve_dprime_c, dprime_c, fit_curve, midpoint  # noqa: E402


def test_two_rate_known_values():
    d, c = dprime_c(84, 100, 16, 100)          # symmetric rates -> c near 0, d' near 2
    assert abs(c) < 1e-9 and 1.8 < d < 2.1
    assert dprime_c(99, 100, 50, 100)[1] < 0   # refuses a lot -> negative c
    assert auroc([2, 3], [0, 1]) == 1.0 and auroc([0], [0]) == 0.5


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
