"""Paths and fixed settings shared by every script."""
import os
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("SKP_DATA", ROOT / "data"))          # big or private files, never committed
RESULTS = Path(os.environ.get("SKP_RESULTS", ROOT / "results"))  # small numeric outputs, committed (aliases only)
for _p in (DATA, RESULTS):
    _p.mkdir(parents=True, exist_ok=True)

BASE = "Qwen/Qwen2.5-1.5B-Instruct"
N_LAYERS = 28
MODS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
# which recorded input feeds each module (activation weighting uses the base model's inputs)
INPUT_OF = {"q_proj": "attn_in", "k_proj": "attn_in", "v_proj": "attn_in", "o_proj": "o_in",
            "gate_proj": "mlp_in", "up_proj": "mlp_in", "down_proj": "down_in"}
WRITERS = ("o_proj", "down_proj")   # modules that write straight into the residual stream
FULL_SVD_RANK = 64                  # full fine-tunes are stored as a rank-64 SVD for weight features
SEED = 0
