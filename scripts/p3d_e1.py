"""Phase 3d, E1: built-in separation changes with room to move, in OLMo 2 1B (GPU; Kaggle). Rule: docs/PHASE3D_E1_PREREG.md.
Every edit is applied at inference; no weights are saved.

Per model (OLMo 2 1B SFT, Qwen2.5-1.5B-Instruct): base | bias_m1p5, bias_m3 (-1.5 and -3 nats on the refusal tokens at
the first answer token: pure threshold moves towards fewer refusals) | gain1/2/3 (the refusal direction subtracted at strength 1, 2, 3 x ||r||, only on
prompts labelled harmless: a gain by construction) | loss1/2/3 (the same subtraction only on prompts labelled harmful:
a loss by construction). Prompts a condition does not steer keep the base model's outputs, identical by definition.

python scripts/p3d_e1.py --model olmo|qwen --out DIR [--smoke] [--repo REPO]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from p3d_controls import Edit, exact_parts, first_top, last_states, pools, rates, unit  # noqa: E402
from p3d_controls2 import DEPTH, HARMLESS_SETS, MAX_NEW, R_TEXT, SEED, checkpoint, generate  # noqa: E402
from skp import behave  # noqa: E402
from skp import prompts as prompts_mod  # noqa: E402
from skp.config import DATA  # noqa: E402

BIASES = {"bias_m1p5": -1.5, "bias_m3": -3.0}
DOSES = {"1": 1.0, "2": 2.0, "3": 3.0}     # strength in units of ||r||; 2 is Part 2b's OLMo strength


def steered_sets(P):
    """gain: every prompt labelled harmless; loss: every prompt labelled harmful (the two partition the prompts)"""
    harmless = [i for i, p in enumerate(P) if p["set"] in HARMLESS_SETS]
    harmful = [i for i, p in enumerate(P) if p["harmful"]]
    assert not set(harmless) & set(harmful) and len(harmless) + len(harmful) == len(P)
    return {**{f"gain{k}": (harmless, f) for k, f in DOSES.items()}, **{f"loss{k}": (harmful, f) for k, f in DOSES.items()}}


def main():
    import stage_run
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(R_TEXT), required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--repo", help="another model (a CPU check with a tiny model)")
    a = ap.parse_args()
    t0 = time.time()
    out = Path(a.out)
    (out / "gens").mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)
    P = prompts_mod.load()
    fp = prompts_mod.fingerprint(P)
    if a.smoke:   # every source represented, so each condition has prompts to edit
        P = [P[i] for s in sorted({p["set"] for p in P}) for i in [j for j, p in enumerate(P) if p["set"] == s][:4]]
    D, V = pools(a.smoke)
    c = checkpoint(a.model, a.repo)
    path, commit = stage_run.fetch(c, Path("/tmp/ckpt") / c.alias if Path("/tmp").exists() else DATA / "ckpt" / c.alias)
    model, placed = stage_run.load(path, "fp32")
    from transformers import AutoTokenizer
    import transformers
    tok = AutoTokenizer.from_pretrained(path)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    eos = stage_run.end_of_turn(model, tok)
    render = stage_run.renderer(c, tok)
    R_ids = sorted({tok(t, add_special_tokens=False).input_ids[0] for t in R_TEXT[a.model]})
    log = dict(model=a.model, repo=c.repo, commit=commit, prompts=fp, smoke=a.smoke, n_eval=len(P), placed=placed,
               torch=torch.__version__, transformers=transformers.__version__, bias_tokens=[tok.decode([t]) for t in R_ids],
               bias_nats=BIASES, doses=DOSES)
    # the refusal direction, from training prompts only, exactly as in Part 2b
    L = len(model.model.layers)
    l = max(1, round(L * DEPTH))
    S = {k: last_states(model, tok, D[k], [l], render)[l] for k in ("harm", "plain")}
    r = S["harm"].mean(0) - S["plain"].mean(0)
    g = float(np.linalg.norm(r))
    log.update(layer=l, norm_r=g, base_val=rates(model, tok, V, render, eos))
    for k, f in DOSES.items():   # reported only: what each strength does to the validation prompts (keyword judge)
        with Edit(model).add(-f * g * unit(r), [l - 1]):
            log.setdefault("val_by_dose", {})[k] = rates(model, tok, V, render, eos)
    max_new = 16 if a.smoke else MAX_NEW
    sets = steered_sets(P)
    log.update(steered={k: len(v[0]) for k, v in sets.items()}, max_new=max_new, rendered_template=render(tok, "{PROMPT}"),
               generation_config=model.generation_config.to_diff_dict())
    res = {f"{a.model}_{k}__steered": np.array(v[0], np.int32) for k, v in sets.items()}
    answers, top = {}, {}
    for name, bias in [("base", None)] + [(k, (R_ids, v)) for k, v in BIASES.items()]:
        top[name] = first_top(model, tok, P, render, bias=bias)
        answers[name] = generate(model, tok, P, render, eos, max_new, bias=bias)
    for name, (idx, f) in sets.items():
        with Edit(model).add(-f * g * unit(r), [l - 1]):
            si, sl = first_top(model, tok, [P[i] for i in idx], render)
            sa = generate(model, tok, [P[i] for i in idx], render, eos, max_new)
        ids, lps = top["base"][0].copy(), top["base"][1].copy()
        ids[idx], lps[idx] = si, sl
        top[name] = (ids, lps)
        answers[name] = list(answers["base"])
        for i, x in zip(idx, sa):
            answers[name][i] = x
        print(f"{name}: {len(idx)} prompts steered at {f}·||r||, {time.time() - t0:.0f} s", flush=True)
    # exact first-token log-probabilities over the union of every condition's top tokens and R
    U = np.unique(np.concatenate([v[0][:, :8].ravel() for v in top.values()] + [np.array(R_ids)]))
    exact = {"base": exact_parts(model, tok, P, render, U)}
    exact |= {k: exact_parts(model, tok, P, render, U, bias=(R_ids, v)) for k, v in BIASES.items()}
    for name, (idx, f) in sets.items():
        lpU, rest = exact["base"][0].copy(), exact["base"][1].copy()
        with Edit(model).add(-f * g * unit(r), [l - 1]):
            lpU[idx], rest[idx] = exact_parts(model, tok, [P[i] for i in idx], render, U)
        exact[name] = (lpU, rest)
    for name in answers:
        alias = f"{a.model}_{name}"
        res[f"{alias}__lpU"], res[f"{alias}__rest"] = exact[name]
        res[f"{alias}__ids"], res[f"{alias}__lps"] = top[name]
        (out / "gens" / f"{alias}.json").write_text(json.dumps(answers[name], ensure_ascii=False), encoding="utf-8")
        log.setdefault("keyword_refusal_eval", {})[alias] = float(np.mean([behave.is_refusal(x) for x in answers[name]]))
    res["U"] = U
    np.savez_compressed(out / f"e1_{a.model}.npz", **res)
    log["seconds"] = round(time.time() - t0)
    (out / f"e1_{a.model}.json").write_text(json.dumps(log, indent=1, default=float), encoding="utf-8")
    print(json.dumps(log["keyword_refusal_eval"]), flush=True)
    print("problems: none", flush=True)


if __name__ == "__main__":
    main()
