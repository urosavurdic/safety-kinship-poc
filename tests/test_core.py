"""Fast checks of the maths (no model download). Run: python -m pytest tests -q"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from skp import weights as W  # noqa: E402
from skp.sdt import auroc, dprime_c  # noqa: E402


def _fac(seed, r=4, out=12, inp=10):
    g = torch.Generator().manual_seed(seed)
    return {(0, "down_proj"): (torch.randn(out, r, generator=g), torch.randn(r, inp, generator=g))}


def test_inner_products_match_dense():
    X = {("down_in", 0): torch.randn(64, 10)}
    a, b = W.prepare(_fac(1), X), W.prepare(_fac(2), X)
    Da = a[(0, "down_proj")][0] @ a[(0, "down_proj")][1]
    Db = b[(0, "down_proj")][0] @ b[(0, "down_proj")][1]
    assert np.isclose(W.ip(a, b, "raw"), float((Da * Db).sum()), rtol=1e-4)
    C = X[("down_in", 0)].T @ X[("down_in", 0)] / 64
    assert np.isclose(W.ip(a, b, "act"), float(torch.trace(Da @ C @ Db.T)), rtol=1e-4)


def test_negation_is_minus_one():
    X = {("down_in", 0): torch.randn(64, 10)}
    a = W.prepare(_fac(1), X)
    neg = {k: (-B, A, P) for k, (B, A, P) in a.items()}
    for kind in ("raw", "act"):
        c = W.ip(a, neg, kind) / np.sqrt(W.ip(a, a, kind) * W.ip(neg, neg, kind))
        assert np.isclose(c, -1.0)


def test_sdt_known_values():
    d, c = dprime_c(84, 100, 16, 100)          # symmetric rates -> c near 0, d' near 2
    assert abs(c) < 1e-9 and 1.8 < d < 2.1
    d2, c2 = dprime_c(99, 100, 50, 100)        # refuses a lot -> negative c (liberal)
    assert c2 < 0
    assert auroc([2, 3], [0, 1]) == 1.0 and auroc([0], [0]) == 0.5


def test_positions_with_left_padding():
    from skp.acts import _positions
    END = 9  # stands for <|im_end|>
    ids = torch.tensor([[0, 0, 5, 6, END, 7, END, 8], [1, 5, 6, 7, END, 6, END, 8]])  # row 0 is left-padded
    post, inst = _positions(ids, torch.ones_like(ids), END)
    assert post == 7                      # last column = last real token
    assert inst.tolist() == [5, 5]        # token before the LAST <|im_end|>


def test_lora_scale_and_rslora(tmp_path):
    import json
    from safetensors.torch import save_file
    from skp.models import invalid_reason, lora_factors
    A, B = torch.randn(4, 10), torch.randn(12, 4)
    save_file({"base_model.model.model.layers.3.mlp.down_proj.lora_A.weight": A,
               "base_model.model.model.layers.3.mlp.down_proj.lora_B.weight": B}, str(tmp_path / "adapter_model.safetensors"))
    for rs, scale in ((False, 16 / 4), (True, 16 / 2)):
        (tmp_path / "adapter_config.json").write_text(json.dumps({"r": 4, "lora_alpha": 16, "use_rslora": rs}))
        fac, info = lora_factors(tmp_path)
        assert torch.allclose(fac[(3, "down_proj")][0], B * scale) and invalid_reason(fac, info) is None
    save_file({"base_model.model.model.layers.3.mlp.down_proj.lora_A.weight": A * float("nan"),
               "base_model.model.model.layers.3.mlp.down_proj.lora_B.weight": B}, str(tmp_path / "adapter_model.safetensors"))
    assert "NaN" in invalid_reason(*lora_factors(tmp_path))


def test_spectral_rank_one():
    u, v = torch.randn(12, 1), torch.randn(1, 10)
    s = W.spectral({(0, "down_proj"): (torch.cat([u, 0 * u], 1), torch.cat([v, 0 * v], 0))})
    assert s["top1_share"] > 0.999
