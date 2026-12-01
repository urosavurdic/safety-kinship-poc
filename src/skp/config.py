"""Paths and fixed settings shared by every script."""
import os
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("SKP_DATA", ROOT / "data"))          # big or private files, never committed
RESULTS = Path(os.environ.get("SKP_RESULTS", ROOT / "results"))  # small numeric outputs, committed (aliases only)
SMOKE = os.environ.get("SKP_SMOKE") == "1"   # a tiny end-to-end run that only checks the pipeline; own folders
OUT = RESULTS / ("phase0_smoke" if SMOKE else "phase0")        # phase-0 numeric results
GENS = DATA / ("phase0_smoke" if SMOKE else "phase0") / "gens"  # answer texts (local only)
for _p in (DATA, RESULTS):
    _p.mkdir(parents=True, exist_ok=True)

BASE = "Qwen/Qwen2.5-1.5B-Instruct"
MODS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
SEED = 0
MAX_NEW = 32       # answer length in tokens; the keyword judge was checked on answers of this length (archive)
PROBE_LAYER = 19   # hidden-state layer for the inside probe, picked in the first round on prompts not used here
