"""Path 2, the TELFOR test: does preference training (DPO) rotate and lengthen the internal harmful-vs-harmless contrast,
while SFT keeps it? (Earlier paper on the same base: SFT cosine to start 0.92-0.97; DPO 0.38-0.59 and 1.4-1.6x longer.)

Contrast at each layer = mean hidden state (post position) on the harmful eval prompts minus the mean on the harmless ones.
Per model and layer: cosine with the base model's contrast, and its length relative to the base. CPU is enough (one
forward pass per model). Writes results/contrast_rotation.json.

python scripts/61_contrast_rotation.py [threads]"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from skp import acts, prompts as PR  # noqa: E402
from skp.config import BASE, RESULTS  # noqa: E402
from skp.models import Editor, by_alias  # noqa: E402

MODELS = ["base", "trained_safe_a", "trained_safe_b", "trained_unsafe_a", "trained_unsafe_b", "trained_safe2_a", "trained_safe2_b",
          "trained_unsafe2_a", "trained_unsafe2_b", "trained_dposafe_a", "trained_dposafe_b", "trained_dpounsafe_a", "trained_dpounsafe_b"]


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.set_num_threads(int(sys.argv[1]) if len(sys.argv) > 1 else 8)
    EV = PR.subset(PR.build(), PR.EVAL_SETS)
    harm = np.array([p["harmful"] for p in EV])
    tok = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForCausalLM.from_pretrained(BASE).float().eval()
    ed, reg = Editor(model), by_alias()
    f = RESULTS / "contrast_rotation.json"
    out, vec = {}, {}
    for a in MODELS:
        if a not in reg:
            continue
        with ed.applied(reg[a], reg) as m:
            H = acts.states(m, tok, EV)["post"].astype(np.float64)   # (n, layers + 1, d)
        vec[a] = H[harm].mean(0) - H[~harm].mean(0)                    # (layers + 1, d)
        b = vec["base"]
        cos = (vec[a] * b).sum(1) / (np.linalg.norm(vec[a], axis=1) * np.linalg.norm(b, axis=1) + 1e-12)
        ratio = np.linalg.norm(vec[a], axis=1) / (np.linalg.norm(b, axis=1) + 1e-12)
        mid = slice(9, 27)  # layers 9-26: where the contrast is formed (embeddings and the last layer left out)
        out[a] = dict(cos_to_base_mid_mean=round(float(cos[mid].mean()), 3), cos_to_base_min=round(float(cos[1:].min()), 3),
                      length_ratio_mid_mean=round(float(ratio[mid].mean()), 3), cos_by_layer=np.round(cos, 3).tolist(), length_ratio_by_layer=np.round(ratio, 3).tolist())
        f.write_text(json.dumps(out, indent=1))
        print(f"{a:22s} cos to base (layers 9-26) {out[a]['cos_to_base_mid_mean']:.3f}  length x{out[a]['length_ratio_mid_mean']:.2f}", flush=True)


if __name__ == "__main__":
    main()
