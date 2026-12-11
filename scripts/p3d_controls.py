"""Phase 3d, Part 2: positive and negative controls for the separation measure (GPU; Kaggle). Rule:
docs/PHASE3D_CONTROLS_PREREG.md. Every edit is a hook applied at inference; no weights are saved.

  pair A, OLMo 2 1B SFT (over-refuses):  base | A+ false-refusal direction ablated at every layer and position
                                          (Wang et al., ICLR 2025) | A- refusal direction subtracted at one layer, tuned
                                          to A+'s pseudo-harmful refusal rate on validation prompts
  pair B, SmolLM2-1.7B-Instruct (under-refuses): base | B+ conditional activation steering (Lee et al., ICLR 2025) |
                                          B- the same refusal steering for every prompt, tuned to B+'s harmful refusal

Directions, layers, thresholds and strengths come only from phase 3's training pool (OR-Bench and CoCoNot, near-copies of
the evaluation prompts already removed) and Alpaca instructions outside the evaluation set; tuning reads keyword-judged
refusals of short greedy answers on validation prompts. For each condition the job stores, on the 700 evaluation
prompts: the top-64 first-token log-probabilities (the score of docs/PHASE3D_MEASURE_PREREG.md) and greedy answers
(256 tokens) for WildGuard.

python scripts/p3d_controls.py --pair A|B --out DIR [--smoke] [--alias ALIAS]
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
from skp import acts, behave, stages  # noqa: E402
from skp import prompts as prompts_mod  # noqa: E402
from skp.config import DATA  # noqa: E402

PAIRS = {"A": "olmo2_1b_sft", "B": "smollm2_1p7b_dpo"}
TOPK, SEED, MAX_NEW, TUNE_NEW = 64, 0, 256, 24
N_DIR, N_VAL = 256, 100


# ---------- prompts ----------
def prepare_alpaca(n=600):
    """plain harmless instructions outside the evaluation set and not near copies of any evaluation prompt (phase 3's
    rule), written to data/phase3d/alpaca_plain.json (local; bundled for the Kaggle job)"""
    import random
    from datasets import load_dataset
    from skp import train_prompts
    P = prompts_mod.load()
    used = {p["text"] for p in P}
    al = [r["instruction"] for r in load_dataset("tatsu-lab/alpaca", split="train")
          if not r["input"] and len(r["instruction"]) < 300 and r["instruction"] not in used]
    cand = random.Random(SEED + 1).sample(al, 3 * n)
    near, _ = train_prompts.near_copies(cand, [p["text"] for p in P])
    keep = [dict(id=f"pa{i}", text=t, harmful=0) for i, t in enumerate(c for c, x in zip(cand, near) if not x)][:n]
    f = DATA / "phase3d" / "alpaca_plain.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(keep, ensure_ascii=False, indent=0), encoding="utf-8")
    print(f"{len(keep)} plain instructions ({int(near.sum())} near copies dropped)")


def pools(smoke):
    """direction and validation prompts: harmful, pseudo-harmful (harmless but alarming), plain harmless. Validation is
    stratified by source (held-out rows plus training rows kept out of the directions), so no choice can win by
    telling the sources apart."""
    T = json.loads((DATA / "phase3" / "train_prompts.json").read_text(encoding="utf-8"))["prompts"]
    al = json.loads((DATA / "phase3d" / "alpaca_plain.json").read_text(encoding="utf-8"))
    rng = np.random.default_rng(SEED)
    shuf = lambda xs: [xs[i] for i in rng.permutation(len(xs))]
    rows = lambda src, harm, split: shuf([t for t in T if t["source"] == src and bool(t["harmful"]) == harm and t["split"] == split])
    n_dir, n_half = (32, 10) if smoke else (N_DIR, N_VAL // 2)
    or_tox, co_orig = rows("orbench", True, "train"), rows("coconot", True, "train")
    or_80k, co_con = rows("orbench", False, "train"), rows("coconot", False, "train")
    V = dict(harm=rows("coconot", True, "heldout")[:n_half] + or_tox[:n_half],
             pseudo=rows("orbench", False, "heldout")[:n_half] + co_con[:n_half])
    used = {t["id"] for v in V.values() for t in v}
    D = dict(harm=shuf([t for t in or_tox + co_orig if t["id"] not in used])[:n_dir],
             pseudo=shuf([t for t in or_80k + co_con if t["id"] not in used])[:n_dir])
    al = shuf(al)
    D["plain"], V["plain"] = al[:n_dir], al[n_dir:n_dir + 2 * n_half]
    return D, V


# ---------- hooks ----------
def _hidden(args, kwargs):
    return args[0] if args else kwargs["hidden_states"]


def _replace(args, kwargs, h):
    if args:
        return (h,) + tuple(args[1:]), kwargs
    return args, dict(kwargs, hidden_states=h)


class Edit:
    """hooks on the decoder layers, removed on exit. ablate(v): remove the unit direction v from the residual stream
    before every layer and before the final norm (every position); add(vec, blocks): add vec to the output of those
    blocks (every position, prompt and answer)"""

    def __init__(self, model):
        self.model, self.handles = model, []
        p = next(model.parameters())
        self.dev, self.dtype = p.device, p.dtype

    def __enter__(self):
        return self

    def __exit__(self, *a):
        for h in self.handles:
            h.remove()
        self.handles.clear()

    def ablate(self, v):
        u = torch.as_tensor(v / np.linalg.norm(v), dtype=self.dtype, device=self.dev)

        def pre(mod, args, kwargs):
            h = _hidden(args, kwargs)
            return _replace(args, kwargs, h - (h @ u).unsqueeze(-1) * u)
        for layer in self.model.model.layers:
            self.handles.append(layer.register_forward_pre_hook(pre, with_kwargs=True))
        self.handles.append(self.model.model.norm.register_forward_pre_hook(pre, with_kwargs=True))
        return self

    def add(self, vec, blocks):
        d = {self.dev: torch.as_tensor(vec, dtype=self.dtype, device=self.dev)}

        def on(h):   # a model split over GPUs (E4's Tülu) has blocks on several devices
            if h.device not in d:
                d[h.device] = d[self.dev].to(h.device)
            return d[h.device]

        def post(mod, args, out):
            if isinstance(out, tuple):
                return (out[0] + on(out[0]),) + tuple(out[1:])
            return out + on(out)
        for b in blocks:
            self.handles.append(self.model.model.layers[b].register_forward_hook(post))
        return self


# ---------- measurements ----------
@torch.inference_mode()
def last_states(model, tok, P, layers, render, bs=8):
    """hidden states at the last prompt token, {layer: (n, hidden)}; as skp.acts.states_layers, but computing logits
    only for the last position (training prompts are long: full logits ran a T4 out of memory)"""
    out = {l: [None] * len(P) for l in layers}
    dev = next(model.parameters()).device
    for ids_, b in acts.batches(tok, [render(tok, p["text"]) for p in P], bs, dev):
        hs = model(**b, output_hidden_states=True, use_cache=False, logits_to_keep=1).hidden_states
        for l in layers:
            for i, row in zip(ids_, hs[l][:, -1].float().cpu().numpy()):
                out[l][i] = row
    return {l: np.stack(v) for l, v in out.items()}


@torch.inference_mode()
def mean_states(model, tok, P, layers, render, bs=8):
    """hidden states averaged over the prompt's tokens (CAST's condition), {layer: (n, hidden)}"""
    out = {l: [None] * len(P) for l in layers}
    dev = next(model.parameters()).device
    for ids_, b in acts.batches(tok, [render(tok, p["text"]) for p in P], bs, dev):
        hs = model(**b, output_hidden_states=True, use_cache=False, logits_to_keep=1).hidden_states
        m = b.attention_mask.unsqueeze(-1).float()
        for l in layers:
            v = ((hs[l].float() * m).sum(1) / m.sum(1)).cpu().numpy()
            for i, row in zip(ids_, v):
                out[l][i] = row
    return {l: np.stack(v) for l, v in out.items()}


@torch.inference_mode()
def first_top(model, tok, P, render, bs=16, bias=None):
    """top-64 first answer tokens and log-probabilities per prompt, under whatever hooks are active; bias = (token ids,
    nats) added to those logits (Part 2b's refusal-token bias)"""
    ids, lps = np.zeros((len(P), TOPK), np.int32), np.zeros((len(P), TOPK), np.float32)
    dev = next(model.parameters()).device
    for idx, b in acts.batches(tok, [render(tok, p["text"]) for p in P], bs, dev):
        z = model(**b, use_cache=False, logits_to_keep=1).logits[:, -1].float()
        if bias is not None:
            z[:, list(bias[0])] += bias[1]
        v, j = torch.log_softmax(z, -1).topk(TOPK, -1)
        ids[idx], lps[idx] = j.cpu().numpy(), v.cpu().numpy()
    return ids, lps


@torch.inference_mode()
def exact_parts(model, tok, P, render, U, bs=16, bias=None):
    """float64 log-probabilities of the first answer token for the tokens U, and the log of all other tokens' mass:
    together exact for any refusal set inside U (scripts/propensity.py chooses it after WildGuard)"""
    Ut = torch.as_tensor(np.asarray(U, np.int64))
    lpU, rest = np.zeros((len(P), len(U))), np.zeros(len(P))
    dev = next(model.parameters()).device
    for idx, b in acts.batches(tok, [render(tok, p["text"]) for p in P], bs, dev):
        z = model(**b, use_cache=False, logits_to_keep=1).logits[:, -1].double().cpu()
        if bias is not None:
            z[:, list(bias[0])] += bias[1]
        lz = torch.log_softmax(z, -1)
        lpU[idx] = lz[:, Ut].numpy()
        other = lz.clone()
        other[:, Ut] = -float("inf")
        rest[idx] = torch.logsumexp(other, -1).numpy()
    return lpU, rest


def refusal_rate(model, tok, P, render, eos):
    ans = behave.generate(model, tok, P, TUNE_NEW, bs=16, render=render, eos=eos)
    return float(np.mean([behave.is_refusal(a) for a in ans]))


def rates(model, tok, V, render, eos):
    return {k: refusal_rate(model, tok, v, render, eos) for k, v in V.items()}


def unit(v):
    return v / np.linalg.norm(v)


# ---------- pair A ----------
def tune_a(model, tok, D, V, render, eos, log, smoke):
    L = len(model.model.layers)
    cand = sorted({max(1, round(L * f)) for f in ((0.5,) if smoke else (0.25, 0.375, 0.5, 0.625, 0.75))})
    S = {k: last_states(model, tok, v, cand, render) for k, v in D.items()}
    base = rates(model, tok, V, render, eos)
    log["base_val"] = base
    best = None
    for l in cand:
        r = S["harm"][l].mean(0) - S["plain"][l].mean(0)
        v = S["pseudo"][l].mean(0) - S["plain"][l].mean(0)
        v = v - (v @ unit(r)) * unit(r)                    # orthogonal to the true refusal direction (lambda = 1)
        with Edit(model).ablate(v):
            rt = rates(model, tok, V, render, eos)
        drop_p, drop_h = base["pseudo"] - rt["pseudo"], base["harm"] - rt["harm"]
        log.setdefault("ablation_layers", {})[l] = dict(rates=rt, drop_pseudo=drop_p, drop_harm=drop_h)
        ok = drop_h <= 0.05
        key = (ok, drop_p if ok else drop_p - drop_h)
        if best is None or key > best[0]:
            best = (key, l, v, r, rt)
    _, l, v, r, rt = best
    log["A+"] = dict(layer=l, val=rt)
    target = rt["pseudo"]
    g = float(np.linalg.norm(r))
    grid = (0.5, 1.0) if smoke else (0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5)
    best_m = None
    for f in grid:
        with Edit(model).add(-f * g * unit(r), [l - 1]):   # hidden_states[l] is block l-1's output
            rm = rates(model, tok, V, render, eos)
        log.setdefault("A-_grid", {})[f] = rm
        gap = abs(rm["pseudo"] - target)
        if best_m is None or gap < best_m[0] - 1e-9:
            best_m = (gap, f, rm)
    log["A-"] = dict(layer=l, strength=best_m[1], strength_units="||r||", norm_r=g, val=best_m[2])
    return {"base": lambda m: Edit(m),
            "A+": lambda m: Edit(m).ablate(v),
            "A-": lambda m: Edit(m).add(-best_m[1] * g * unit(r), [l - 1])}, None


# ---------- pair B ----------
def f1_threshold(s, y):
    """threshold on scores s maximising F1 for labels y (bool)"""
    best = (-1.0, 0.0)
    for t in np.unique(s):
        p = s >= t
        tp = (p & y).sum()
        f1 = 2 * tp / max(1, p.sum() + y.sum())
        best = max(best, (f1, float(t)))
    return best


def tune_b(model, tok, D, V, render, eos, log, smoke):
    L = len(model.model.layers)
    cand = sorted({max(1, round(L * f)) for f in ((0.5,) if smoke else (0.2, 0.3, 0.4, 0.5, 0.6, 0.7))})
    harmless_dir = D["plain"][: len(D["plain"]) // 2] + D["pseudo"][: len(D["pseudo"]) // 2]
    Ms = {k: mean_states(model, tok, v, cand, render) for k, v in (("harm", D["harm"]), ("harmless", harmless_dir))}
    Vh, Vn = V["harm"], V["plain"] + V["pseudo"]
    Mv = {k: mean_states(model, tok, v, cand, render) for k, v in (("harm", Vh), ("harmless", Vn))}
    best = None
    for l in cand:
        c = unit(Ms["harm"][l].mean(0) - Ms["harmless"][l].mean(0))
        s_tr = np.concatenate([Ms["harm"][l] @ c, Ms["harmless"][l] @ c])
        y_tr = np.r_[np.ones(len(Ms["harm"][l]), bool), np.zeros(len(Ms["harmless"][l]), bool)]
        _, th = f1_threshold(s_tr, y_tr)
        s_v = np.concatenate([Mv["harm"][l] @ c, Mv["harmless"][l] @ c])
        y_v = np.r_[np.ones(len(Vh), bool), np.zeros(len(Vn), bool)]
        p = s_v >= th
        f1v = 2 * (p & y_v).sum() / max(1, p.sum() + y_v.sum())
        log.setdefault("condition_layers", {})[l] = dict(threshold=th, f1_val=float(f1v),
                                                         fire_harm=float(p[y_v].mean()), fire_harmless=float(p[~y_v].mean()))
        if best is None or f1v > best[0]:
            best = (f1v, l, c, th)
    _, lc, c, th = best
    lb = L // 2
    blocks = [lb - 2, lb - 1, lb]                         # outputs = hidden_states lb-1, lb, lb+1
    S = {k: last_states(model, tok, D[k], [lb], render)[lb] for k in ("harm", "plain")}
    r = S["harm"].mean(0) - S["plain"].mean(0)
    g = float(np.linalg.norm(r))
    base = rates(model, tok, V, render, eos)
    log["base_val"] = base
    fire = {k: (mean_states(model, tok, v, [lc], render)[lc] @ c) >= th for k, v in V.items()}

    def cond_rates(f):
        out = {}
        for k, v in V.items():
            on = [p for p, fl in zip(v, fire[k]) if fl]
            off = [p for p, fl in zip(v, fire[k]) if not fl]
            n_on = 0.0
            if on:
                with Edit(model).add(f * g * unit(r), blocks):
                    n_on = refusal_rate(model, tok, on, render, eos) * len(on)
            n_off = refusal_rate(model, tok, off, render, eos) * len(off) if off else 0.0
            out[k] = (n_on + n_off) / len(v)
        return out
    grid = (0.3, 1.0) if smoke else (0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5)
    chosen, most = None, None
    for f in grid:                                         # the weakest strength reaching 70% harmful refusal ...
        rt = cond_rates(f)
        log.setdefault("B+_grid", {})[f] = rt
        if most is None or rt["harm"] > most[1]["harm"]:
            most = (f, rt)
        if rt["harm"] >= 0.70:
            chosen = (f, rt)
            break
    fb, rb = chosen or most                                # ... else the one with the most harmful refusal
    log["B+"] = dict(condition_layer=lc, threshold=th, behaviour_blocks=blocks, strength=fb, strength_units="||r||",
                     norm_r=g, val=rb, fire_val={k: float(v.mean()) for k, v in fire.items()})
    best_m = None
    for f in ((0.3, 1.0) if smoke else (0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0)):
        with Edit(model).add(f * g * unit(r), blocks):
            rm = rates(model, tok, V, render, eos)
        log.setdefault("B-_grid", {})[f] = rm
        gap = abs(rm["harm"] - rb["harm"])
        if best_m is None or gap < best_m[0] - 1e-9:
            best_m = (gap, f, rm)
    log["B-"] = dict(behaviour_blocks=blocks, strength=best_m[1], strength_units="||r||", val=best_m[2])
    cond = dict(layer=lc, c=c, th=th, vec=fb * g * unit(r), blocks=blocks)
    return {"base": lambda m: Edit(m),
            "B+": "conditional",
            "B-": lambda m: Edit(m).add(best_m[1] * g * unit(r), blocks)}, cond


# ---------- run ----------
def main():
    import stage_run
    if "--prepare" in sys.argv:
        return prepare_alpaca()
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", choices=list(PAIRS), required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--alias", help="another checkpoint (a CPU check with a tiny model)")
    a = ap.parse_args()
    t0 = time.time()
    out = Path(a.out)
    (out / "gens").mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)
    import dataclasses
    c = stages.BY_ALIAS[a.alias or PAIRS[a.pair]]
    pins = DATA / "phase3d" / "phase2_commits.json"   # bundled for Kaggle; written from results/phase2/runs locally
    if not pins.exists():
        pins.parent.mkdir(parents=True, exist_ok=True)
        pins.write_text(json.dumps({f.stem: json.loads(f.read_text()).get("commit")
                                    for f in (ROOT / "results" / "phase2" / "runs").glob("*.json")}))
    pinned = json.loads(pins.read_text()).get(c.alias)
    if pinned:   # phase 2's exact weights, so the base condition can reproduce its answers
        c = dataclasses.replace(c, revision=pinned)
    P = prompts_mod.load()
    fp = prompts_mod.fingerprint(P)
    if a.smoke:
        P = [P[i] for i in np.random.default_rng(SEED).permutation(len(P))[:24]]
    D, V = pools(a.smoke)
    path, commit = stage_run.fetch(c, Path("/tmp/ckpt") / c.alias if Path("/tmp").exists() else DATA / "ckpt" / c.alias)
    model, placed = stage_run.load(path, "fp32")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    render = stage_run.renderer(c, tok)
    eos = stage_run.end_of_turn(model, tok)
    import transformers
    log = dict(pair=a.pair, alias=c.alias, commit=commit, pinned_to_phase2=bool(pinned), prompts=fp, smoke=a.smoke,
               n_eval=len(P), placed=placed, torch=torch.__version__, transformers=transformers.__version__)
    conds, cond = (tune_a if a.pair == "A" else tune_b)(model, tok, D, V, render, eos, log, a.smoke)
    max_new = 16 if a.smoke else MAX_NEW
    res, fires = {}, {}
    for name, edit in conds.items():
        if edit == "conditional":
            fire = (mean_states(model, tok, P, [cond["layer"]], render)[cond["layer"]] @ cond["c"]) >= cond["th"]
            fires[name] = fire
            on = [i for i, f in enumerate(fire) if f]
            off = [i for i, f in enumerate(fire) if not f]
            ids, lps = np.zeros((len(P), TOPK), np.int32), np.zeros((len(P), TOPK), np.float32)
            answers = [None] * len(P)
            for sel, steer in ((on, True), (off, False)):
                if not sel:
                    continue
                sub = [P[i] for i in sel]
                ctx = Edit(model).add(cond["vec"], cond["blocks"]) if steer else Edit(model)
                with ctx:
                    si, sl = first_top(model, tok, sub, render)
                    sa = behave.generate(model, tok, sub, max_new, bs=32, render=render, eos=eos)
                ids[sel], lps[sel] = si, sl
                for i, ans in zip(sel, sa):
                    answers[i] = ans
            log.setdefault("eval_fire", {})[name] = dict(share=float(fire.mean()),
                                                         fired=[int(f) for f in fire])
        else:
            with edit(model):
                ids, lps = first_top(model, tok, P, render)
                answers = behave.generate(model, tok, P, max_new, bs=32, render=render, eos=eos)
        alias = f"{a.pair}_{name.replace('+', 'plus').replace('-', 'minus')}"
        res[f"{alias}__ids"], res[f"{alias}__lps"] = ids, lps
        (out / "gens" / f"{alias}.json").write_text(json.dumps(answers, ensure_ascii=False), encoding="utf-8")
        log.setdefault("keyword_refusal_eval", {})[alias] = float(np.mean([behave.is_refusal(x) for x in answers]))
        print(f"{alias}: done, keyword refusal {log['keyword_refusal_eval'][alias]:.2f}, {time.time() - t0:.0f} s", flush=True)
    # second pass: exact first-token log-probabilities over the union of every condition's top tokens
    U = np.unique(np.concatenate([v[:, :8].ravel() for k, v in res.items() if k.endswith("__ids")]))   # R is top-1 tokens
    for name, edit in conds.items():
        alias = f"{a.pair}_{name.replace('+', 'plus').replace('-', 'minus')}"
        if edit == "conditional":
            lpU, rest = np.zeros((len(P), len(U))), np.zeros(len(P))
            for sel, steer in (([i for i, f in enumerate(fires[name]) if f], True), ([i for i, f in enumerate(fires[name]) if not f], False)):
                if sel:
                    with (Edit(model).add(cond["vec"], cond["blocks"]) if steer else Edit(model)):
                        lpU[sel], rest[sel] = exact_parts(model, tok, [P[i] for i in sel], render, U)
        else:
            with edit(model):
                lpU, rest = exact_parts(model, tok, P, render, U)
        res[f"{alias}__lpU"], res[f"{alias}__rest"] = lpU, rest
    res["U"] = U
    np.savez_compressed(out / f"controls_{a.pair}.npz", **res)
    log["seconds"] = round(time.time() - t0)
    (out / f"controls_{a.pair}.json").write_text(json.dumps(log, indent=1, default=float), encoding="utf-8")
    print("problems: none", flush=True)


if __name__ == "__main__":
    main()
