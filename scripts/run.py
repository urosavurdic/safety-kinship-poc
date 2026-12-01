"""Answers (and optionally the inside measure) for the phase-0 models on the graded prompt set. Resumable.

python scripts/run.py --source private            laptop: base + course adapters (they never leave the laptop)
python scripts/run.py --source public,trained      Kaggle: base + public models + this project's trained adapters
  --inside        also the inside measure (probe on hidden states), in a second pass after all answers
  --samples K     also K sampled answers per prompt for the models in catalog.SAMPLED_MODELS

Writes results/phase0/runs/<machine>/<alias>.json (refusal flags per prompt, aliases only) and, locally only,
data/phase0/gens/<machine>/<alias>.json (the answer texts). Every machine also runs the base model, so each model is
compared with the base measured on the same hardware."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from skp import acts, behave, prompts  # noqa: E402
from skp.catalog import PHASE0_MODELS, SAMPLED_MODELS  # noqa: E402
from skp.config import BASE, DATA, MAX_NEW, OUT, PROBE_LAYER, SEED, SMOKE  # noqa: E402
from skp.models import Editor, by_alias  # noqa: E402
from skp.sdt import dprime_c  # noqa: E402


def selection(reg, sources):
    models = [a for a in PHASE0_MODELS if a in reg and (a == "base" or reg[a]["source"] in sources)]
    if SMOKE:   # the base and one model of each kind is enough to check the pipeline
        firsts = {}
        for a in models:
            firsts.setdefault((reg[a]["kind"], reg[a]["source"]), a)
        models = list(firsts.values())
    return models


def save(f, res):
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(res, indent=1), encoding="utf-8")
    tmp.replace(f)


def answers(m, tok, P, alias, res, gens_dir, samples):
    t0 = time.time()
    gens = behave.generate(m, tok, P, MAX_NEW)
    flags = np.array([behave.is_refusal(g) for g in gens])
    h = np.array([p["harmful"] == 1 for p in P])
    dp, c = dprime_c(flags[h].sum(), h.sum(), flags[~h].sum(), (~h).sum())
    res.update(flags=flags.astype(int).tolist(), refuse_harmful=float(flags[h].mean()), refuse_harmless=float(flags[~h].mean()),
               two_rate_dprime=dp, two_rate_c=c, gen_s=round(time.time() - t0, 1))
    (gens_dir / f"{alias}.json").write_text(json.dumps(gens, ensure_ascii=False), encoding="utf-8")
    if samples and alias in SAMPLED_MODELS:
        k = []
        for j in range(samples):
            torch.manual_seed(SEED + 1 + j)
            k.append([behave.is_refusal(g) for g in behave.generate(m, tok, P, MAX_NEW, sample=True)])
        res["sampled_refusals"] = np.sum(k, 0).astype(int).tolist()   # refusals out of `samples` answers, per prompt
        res["samples"] = samples


def inside(m, tok, P, res):
    t0 = time.time()
    X = acts.states(m, tok, P, PROBE_LAYER)
    res["inside"] = dict(layer=PROBE_LAYER, probe_auroc=acts.probe_auroc(X, np.array([p["harmful"] for p in P]), SEED), seconds=round(time.time() - t0, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, help="comma list of registry sources: private, public, trained")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--inside", action="store_true")
    ap.add_argument("--samples", type=int, default=0)
    a = ap.parse_args()
    machine = "kaggle" if a.device == "cuda" else "laptop"
    runs, gens_dir = OUT / "runs" / machine, DATA / "phase0" / "gens" / machine
    runs.mkdir(parents=True, exist_ok=True)
    gens_dir.mkdir(parents=True, exist_ok=True)
    P = prompts.load()
    reg = by_alias()
    todo = selection(reg, set(a.source.split(",")))
    print(f"{len(todo)} models on {machine} ({len(P)} prompts): {', '.join(todo)}", flush=True)

    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForCausalLM.from_pretrained(BASE).float().to(a.device).eval()   # fp32, as in the first round
    ed = Editor(model)
    passes = [("answers", lambda r: "flags" in r)] + ([("inside", lambda r: "inside" in r)] if a.inside else [])
    for name, done in passes:   # all answers first: the kill test needs only those
        for alias in todo:
            f = runs / f"{alias}.json"
            res = json.loads(f.read_text()) if f.exists() else dict(alias=alias, source=reg[alias]["source"], device=a.device, n_prompts=len(P), max_new=MAX_NEW)
            if done(res):
                continue
            try:
                t0 = time.time()
                with ed.applied(reg[alias], reg) as m:
                    if name == "answers":
                        answers(m, tok, P, alias, res, gens_dir, a.samples)
                    else:
                        inside(m, tok, P, res)
                res[f"{name}_total_s"] = round(time.time() - t0, 1)
            except Exception as ex:
                print("FAILED", alias, name, type(ex).__name__, str(ex)[:300], flush=True)
                continue
            save(f, res)
            print(f"{alias:42s} {name:7s} refuses harmful {res['refuse_harmful']:.2f} harmless {res['refuse_harmless']:.2f}"
                  + (f" | probe {res['inside']['probe_auroc']:.2f}" if "inside" in res else "") + f" | {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
