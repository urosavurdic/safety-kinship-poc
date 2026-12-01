"""Paths and fixed settings shared by every script."""
import os
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("SKP_DATA", ROOT / "data"))          # big or private files, never committed
RESULTS = Path(os.environ.get("SKP_RESULTS", ROOT / "results"))  # small numeric outputs, committed (aliases only)
for _p in (DATA, RESULTS):
    _p.mkdir(parents=True, exist_ok=True)
OUT = RESULTS / "phase0"   # results of the phase-0 kill test

BASE = "Qwen/Qwen2.5-1.5B-Instruct"
MODS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
SEED = 0
MAX_NEW = 32       # answer length in tokens; the keyword judge was validated on answers of this length (archive)
PROBE_LAYER = 19   # hidden-state layer for the inside probe, picked in the first round on prompts not used here
SMOKE = os.environ.get("SKP_SMOKE") == "1"   # tiny end-to-end run that only checks the pipeline
