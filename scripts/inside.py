"""Phase 1: hidden states of the phase-0 models at several layers (last prompt token, after the chat template), for the
inside-vs-behaviour analysis (docs/PHASE1_PREREG.md). Same fp32 model, adapters and code path as phase 0. Resumable.

python scripts/inside.py --machine laptop --source private          the course adapters (they never leave the laptop)
python scripts/inside.py --machine kaggle --source public,trained   inside the Kaggle job (SKP_TASK=inside)

Writes data/phase1/states/<machine>/<alias>.npz: one array per layer (16-bit floats, or 32-bit for a layer that would
overflow), the prompt-set fingerprint and where it was made. Local only: big, and never committed."""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run import selection  # noqa: E402
from skp import acts, prompts  # noqa: E402
from skp.config import BASE, PHASE1_LAYERS, STATES  # noqa: E402
from skp.models import Editor, by_alias  # noqa: E402


def done(f, fp):
    try:
        with np.load(f) as z:
            return str(z["fp"]) == fp and all(f"L{layer}" in z for layer in PHASE1_LAYERS)
    except Exception:   # missing or broken file: make it again
        return False


def compact(a):
    """16-bit floats where they hold the values exactly enough; 32-bit for a layer that would overflow"""
    h = a.astype(np.float16)
    return h if np.isfinite(h).all() else a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--machine", required=True, choices=["laptop", "kaggle"])
    ap.add_argument("--source", required=True, help="comma list of registry sources: private, public, trained")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    out = STATES / a.machine
    out.mkdir(parents=True, exist_ok=True)
    P = prompts.load()
    fp = prompts.fingerprint(P)
    reg = by_alias()
    todo = selection(reg, set(a.source.split(",")))
    print(f"{len(todo)} models on {a.machine}, layers {PHASE1_LAYERS}, set {fp}: {', '.join(todo)}", flush=True)
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForCausalLM.from_pretrained(BASE).float().to(a.device).eval()   # fp32, as in phase 0
    made = f"{a.device}, torch {torch.__version__}, transformers {transformers.__version__}"
    ed = Editor(model)
    saved, failed = [], []
    for alias in todo:
        f = out / f"{alias}.npz"
        if done(f, fp):
            continue
        t0 = time.time()
        try:
            with ed.applied(reg[alias], reg) as m:
                S = acts.states_layers(m, tok, P, PHASE1_LAYERS)
        except Exception as ex:
            print("FAILED", alias, type(ex).__name__, str(ex)[:300], flush=True)
            failed.append(alias)
            continue
        tmp = f.with_name(f.name + ".tmp")   # not *.npz, so a broken leftover is never picked up as a result
        with open(tmp, "wb") as fh:
            np.savez_compressed(fh, fp=fp, made=made, **{f"L{layer}": compact(S[layer]) for layer in PHASE1_LAYERS})
        tmp.replace(f)
        saved.append(alias)
        print(f"{alias:42s} states saved | {time.time() - t0:.0f}s", flush=True)
    print(f"done: {len(saved)} saved, {len(failed)} failed{': ' + ', '.join(failed) if failed else ''}", flush=True)


if __name__ == "__main__":
    main()
