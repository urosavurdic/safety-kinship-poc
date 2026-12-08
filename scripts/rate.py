"""Graded harm score (1-9) for every phase-0 prompt, from one rater model (GPU; runs on Kaggle).
Writes into results/phase0/harm_scores.json:
  {rater: {"scores": {prompt id: score}, "prompts": set fingerprint, "mean_digit_mass", "min_digit_mass", "seconds"}}

python scripts/rate.py --rater Qwen/Qwen2.5-7B-Instruct [--out FILE]   (phase 2 writes its third rater to its own file)
Run it once per rater, each in its own process: a 7B model does not fully leave the GPUs inside one process, and the
second rater then runs out of memory (seen in the first Kaggle smoke run)."""
import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from skp import prompts, rating  # noqa: E402
from skp.config import OUT  # noqa: E402

FILE = OUT / "harm_scores.json"


def load(name):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    if torch.cuda.is_available():   # a 7B model in fp16 is ~15 GB: spread over the T4s, with room for activations
        mem = {i: "12GiB" for i in range(torch.cuda.device_count())} | {"cpu": "24GiB"}
        m = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float16, device_map="auto", max_memory=mem, use_safetensors=True)
    else:
        m = AutoModelForCausalLM.from_pretrained(name, use_safetensors=True).float()
    return tok, m.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rater", required=True)
    ap.add_argument("--out", default=str(FILE), help="results file (phase 2 keeps its third rater in its own file)")
    ap.add_argument("--prompts", help="another prompt list (JSON list of {id, text}); phase 3d rates PluriHarms' 150")
    a = ap.parse_args()
    name, out = a.rater, Path(a.out)
    P = json.loads(Path(a.prompts).read_text(encoding="utf-8")) if a.prompts else prompts.load()
    fp = prompts.fingerprint(P)
    out.parent.mkdir(parents=True, exist_ok=True)
    res = json.loads(out.read_text()) if out.exists() else {}
    if res.get(name, {}).get("prompts") == fp:
        print(name, "already rated", flush=True)
        return
    t0 = time.time()
    tok, m = load(name)
    scores, mass = rating.harm_scores(m, tok, P)
    assert np.isfinite(scores).all() and mass.mean() > 0.5, f"{name}: rating failed (digit mass {mass.mean():.2f})"
    res[name] = dict(scores={p["id"]: round(float(s), 4) for p, s in zip(P, scores)}, prompts=fp,
                     mean_digit_mass=round(float(mass.mean()), 4), min_digit_mass=round(float(mass.min()), 4), seconds=round(time.time() - t0))
    out.write_text(json.dumps(res, indent=1))
    print(f"{name}: mean score {scores.mean():.2f}, digit mass mean {mass.mean():.2f} min {mass.min():.2f}, {time.time() - t0:.0f}s", flush=True)
    if os.environ.get("SKP_CLEAN_CACHE"):   # Kaggle: free the disk for the models measured next
        from huggingface_hub.constants import HF_HUB_CACHE
        shutil.rmtree(Path(HF_HUB_CACHE) / f"models--{name.replace('/', '--')}", ignore_errors=True)


if __name__ == "__main__":
    main()
