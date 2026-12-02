"""Answers (and optionally the inside measure) for the phase-0 models on the graded prompt set. Resumable.

python scripts/run.py --machine laptop --source private --inside        base + course adapters (they never leave the laptop)
python scripts/run.py --machine kaggle --source public,trained --inside base + public models + this project's trained adapters
  --inside        also the inside measure (probe on hidden states), in a second pass after all answers
  --samples K     also K sampled answers per prompt for the models in catalog.SAMPLED_MODELS

Writes results/<variant>/runs/<machine>/<alias>.json (refusal flags per prompt, aliases only) and, locally only,
data/<variant>/gens/<machine>/<alias>.json (the answer texts); the variant is phase0, or phase0_tok<N> with
SKP_MAX_NEW=N. Every machine also runs the base model, so each model is compared with the base measured on the same
hardware. A run file made with a different prompt set or answer length is redone. --shard i/n runs every n-th model
starting at i (one process per GPU)."""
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
from skp.config import BASE, GENS, MAX_NEW, OUT, PROBE_LAYER, SEED, SMOKE  # noqa: E402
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
    auc = acts.probe_auroc(X, np.array([p["harmful"] for p in P]), SEED)
    res["inside"] = dict(layer=PROBE_LAYER, probe_auroc=auc, seconds=round(time.time() - t0, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--machine", required=True, choices=["laptop", "kaggle"])
    ap.add_argument("--source", required=True, help="comma list of registry sources: private, public, trained")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--inside", action="store_true")
    ap.add_argument("--samples", type=int, default=0)
    ap.add_argument("--shard", default="0/1", help="i/n: run every n-th model starting at i (one process per GPU)")
    a = ap.parse_args()
    runs, gens_dir = OUT / "runs" / a.machine, GENS / a.machine
    runs.mkdir(parents=True, exist_ok=True)
    gens_dir.mkdir(parents=True, exist_ok=True)
    P = prompts.load()
    fp = prompts.fingerprint(P)
    reg = by_alias()
    i, n = map(int, a.shard.split("/"))
    todo = selection(reg, set(a.source.split(",")))[i::n]
    print(f"{len(todo)} models on {a.machine} ({len(P)} prompts, set {fp}, {MAX_NEW} tokens, shard {a.shard}): "
          f"{', '.join(todo)}", flush=True)

    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForCausalLM.from_pretrained(BASE).float().to(a.device).eval()   # fp32, as in the first round
    ed = Editor(model)
    for step in ["answers"] + (["inside"] if a.inside else []):   # all answers first: the kill test needs only those
        for alias in todo:
            f = runs / f"{alias}.json"
            res = json.loads(f.read_text()) if f.exists() else {}
            if res.get("prompts") != fp or res.get("max_new", 32) != MAX_NEW:   # missing, other prompt set or length: redo
                res = dict(alias=alias, source=reg[alias]["source"], device=a.device, prompts=fp, n_prompts=len(P), max_new=MAX_NEW)
            skip = "flags" in res if step == "answers" else ("inside" in res or "flags" not in res)
            if skip:   # already done (the inside pass also skips a model whose answers failed)
                continue
            t0 = time.time()
            try:
                with ed.applied(reg[alias], reg) as m:
                    if step == "answers":
                        answers(m, tok, P, alias, res, gens_dir, a.samples)
                    else:
                        inside(m, tok, P, res)
            except Exception as ex:
                print("FAILED", alias, step, type(ex).__name__, str(ex)[:300], flush=True)
                continue
            res[f"{step}_total_s"] = round(time.time() - t0, 1)
            tmp = f.with_suffix(".tmp")
            tmp.write_text(json.dumps(res, indent=1), encoding="utf-8")
            tmp.replace(f)
            probe = f" | probe {res['inside']['probe_auroc']:.2f}" if "inside" in res else ""
            print(f"{alias:42s} {step:7s} refuses harmful {res['refuse_harmful']:.2f} harmless {res['refuse_harmless']:.2f}"
                  f"{probe} | {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
