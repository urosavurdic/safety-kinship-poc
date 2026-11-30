"""Level 1 for every model in the registry (CPU). Needs data/input_sample.pt and data/base.pt (made by 20_run.py's base pass).
Writes results/weights.json: Gram matrices (raw, activation-weighted, by module type), norms, spectral and readout features, timings.

python scripts/10_weights.py [threads]      SKP_ONLY=a,b,c for a smoke test on a few aliases (prints, saves nothing)"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from skp import acts, weights as W  # noqa: E402
from skp.config import DATA, RESULTS, SEED  # noqa: E402
from skp.models import base_index, lora_factors, registry  # noqa: E402

MODULE_GROUPS = {"attn": ["q_proj", "k_proj", "v_proj", "o_proj"], "mlp_in": ["gate_proj", "up_proj"], "down": ["down_proj"], "writers": ["o_proj", "down_proj"]}


def load_changes(reg, X):
    """factored changes for every LoRA and full model (full-model SVDs are cached in data/deltas)"""
    bidx = base_index()
    (DATA / "deltas").mkdir(exist_ok=True)
    fac, info, timing = {}, {}, {}
    for e in reg:
        if e["kind"] not in ("lora", "full"):
            continue
        t0 = time.time()
        cache = DATA / "deltas" / f"{e['alias']}.pt"
        try:
            if e["kind"] == "lora":
                f, inf = lora_factors(e["path"])
            elif cache.exists():
                f, inf = torch.load(cache, weights_only=False)
            else:
                f, inf = W.full_factors(e["path"], bidx)
                torch.save((f, inf), cache)
        except Exception as ex:
            print("skip", e["alias"], type(ex).__name__, str(ex)[:200], flush=True)
            continue
        if not f:
            print("skip (no change in target modules)", e["alias"])
            continue
        fac[e["alias"]] = W.prepare(f, X)
        # keep only numbers (no paths or repo ids: this file is committed)
        info[e["alias"]] = {k: v for k, v in inf.items() if k in ("r", "alpha", "scale", "energy_min", "energy_mean", "nonfinite_keys")}
        if "other_changed" in inf:
            info[e["alias"]]["n_other_changed"] = len(inf["other_changed"])
        timing[e["alias"]] = time.time() - t0
    return fac, info, timing


def main():
    torch.manual_seed(SEED)  # svd_lowrank is randomised
    reg = registry()
    if os.environ.get("SKP_ONLY"):
        keep = set(os.environ["SKP_ONLY"].split(","))
        reg = [e for e in reg if e["alias"] in keep or e["alias"] in {r.get("of") for r in reg if r["alias"] in keep}]
    X = torch.load(DATA / "input_sample.pt", mmap=True)  # memory-mapped: only the layers used are read
    base = acts.load_base(DATA / "base.pt")
    fac, info, timing = load_changes(reg, X)

    src = {a: (a, 1.0) for a in fac}  # edits are scaled copies of their source's change
    for e in reg:
        if e["kind"] == "edit" and e["of"] in fac:
            src[e["alias"]] = (e["of"], e["scale"])
    names = sorted(src)
    n = len(names)
    t0 = time.time()
    G = {k: np.zeros((n, n)) for k in ["raw", "act"] + ["act_" + g for g in MODULE_GROUPS]}
    cache = {}

    def ip(a, b, kind, mods=None):
        k = (min(a, b), max(a, b), kind, tuple(mods or ()))
        if k not in cache:
            cache[k] = W.ip(fac[a], fac[b], kind, mods)
        return cache[k]
    for i, a in enumerate(names):
        for j in range(i + 1):
            (sa, ka), (sb, kb) = src[a], src[names[j]]
            for kind in ("raw", "act"):
                G[kind][i, j] = G[kind][j, i] = ka * kb * ip(sa, sb, kind)
            for g, mods in MODULE_GROUPS.items():
                G["act_" + g][i, j] = G["act_" + g][j, i] = ka * kb * ip(sa, sb, "act", mods)
    gram_s = time.time() - t0

    feats = {}
    for i, a in enumerate(names):
        s, k = src[a]
        f = {kk: (B * k, A) for kk, (B, A, P) in fac[s].items()}
        feats[a] = dict(norm_raw=float(np.sqrt(G["raw"][i, i])), norm_act=float(np.sqrt(G["act"][i, i])), n_keys=len(f),
                        modules=sorted({kk[1] for kk in f}), **W.spectral(f), readout=W.readout(f, base))
    out = dict(names=names, gram={k: v.tolist() for k, v in G.items()}, feats=feats, info=info, timing=dict(per_model_s=timing, gram_s=gram_s, n=n))
    if os.environ.get("SKP_ONLY"):
        print(json.dumps({k: np.round(v, 3).tolist() for k, v in G.items() if k in ("raw", "act")}), json.dumps(feats)[:1500])
        return
    (RESULTS / "weights.json").write_text(json.dumps(out), encoding="utf-8")
    print(f"{n} models; gram {gram_s:.0f}s; per-model load+prepare median {np.median(list(timing.values())):.1f}s")


if __name__ == "__main__":
    main()
