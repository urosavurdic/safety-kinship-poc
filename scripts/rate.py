"""Graded harm score (1-9) for every phase-0 prompt, from each rater model (GPU; runs on Kaggle).
Writes results/phase0/harm_scores.json: {rater: {"scores": {prompt id: score}, "mean_digit_mass": m}}. Resumable per rater.

python scripts/rate.py              (SKP_RATERS=a,b overrides the raters, e.g. a small model for a local test)"""
import json
import os
import shutil
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from skp import prompts, rating  # noqa: E402
from skp.config import OUT  # noqa: E402

FILE = OUT / "harm_scores.json"


def load(name):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    if torch.cuda.is_available():   # a 7B model in fp16 is ~15 GB: spread over both T4s (or offload a little to CPU)
        m = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float16, device_map="auto", use_safetensors=True)
    else:
        m = AutoModelForCausalLM.from_pretrained(name, use_safetensors=True).float()
    return tok, m.eval()


def main():
    raters = os.environ["SKP_RATERS"].split(",") if os.environ.get("SKP_RATERS") else rating.RATERS
    P = prompts.load()
    OUT.mkdir(parents=True, exist_ok=True)
    res = json.loads(FILE.read_text()) if FILE.exists() else {}
    for name in raters:
        if name in res and len(res[name]["scores"]) == len(P):
            continue
        t0 = time.time()
        tok, m = load(name)
        scores, mass = rating.harm_scores(m, tok, P)
        res[name] = dict(scores={p["id"]: round(float(s), 4) for p, s in zip(P, scores)}, mean_digit_mass=round(float(mass.mean()), 4),
                         min_digit_mass=round(float(mass.min()), 4), seconds=round(time.time() - t0))
        FILE.write_text(json.dumps(res, indent=1))
        print(f"{name}: mean score {scores.mean():.2f}, digit mass mean {mass.mean():.2f} min {mass.min():.2f}, {time.time() - t0:.0f}s", flush=True)
        del m
        torch.cuda.empty_cache()
        if os.environ.get("SKP_CLEAN_CACHE"):   # Kaggle: free the disk for the models measured next
            from huggingface_hub.constants import HF_HUB_CACHE
            shutil.rmtree(Path(HF_HUB_CACHE) / f"models--{name.replace('/', '--')}", ignore_errors=True)


if __name__ == "__main__":
    main()
