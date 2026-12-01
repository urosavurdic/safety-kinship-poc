"""Whole weights vs weight changes: is cos(W0 + dW1, W0 + dW2) a different signal from cos(dW1, dW2)?

cos(W1, W2) = (|W0|^2 + <W0,dW1> + <W0,dW2> + <dW1,dW2>) / (|W1| |W2|). When the changes are small and nearly perpendicular
to W0, 1 - cos(W1, W2) ~ |d1 - d2|^2 / (2 |W0|^2), with d the part of each change perpendicular to W0. So the whole-weight
cosine is a scaled distance between the changes (mostly their sizes). The difference of two whole-weight cosines,
cos(Wm, Wsafe) - cos(Wm, Wunsafe), cancels the model's own size and leaves <dWm, dWsafe - dWunsafe>: the contrastive projection.
Over the 7 projection types x 28 layers. Needs results/weights.json (10_weights.py). Writes results/whole_weights.json."""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from skp.config import DATA, MODS, N_LAYERS, RESULTS  # noqa: E402
from skp.models import Editor, base_index, lora_factors, registry  # noqa: E402

R = {e["alias"]: e for e in registry()}
W = json.loads((RESULTS / "weights.json").read_text())
tab = {x["alias"]: x for x in json.loads((RESULTS / "summary.json").read_text())["table"]}
names = W["names"]
ix = {a: i for i, a in enumerate(names)}
G = np.array(W["gram"]["raw"])

fac = {}
for a in names:
    e = R[a]
    if e["kind"] == "lora":
        fac[a] = lora_factors(e["path"])[0]
    elif e["kind"] == "full":  # the rank-64 SVD cached by 10_weights.py
        fac[a] = torch.load(DATA / "deltas" / f"{a}.pt", weights_only=False)[0]
ip0 = {a: 0.0 for a in fac}  # <W0, dW> for every stored change
w0sq = 0.0
bidx = base_index()
for l in range(N_LAYERS):
    for mod in MODS:
        n = Editor._pname(l, mod)
        with safe_open(str(bidx[n]), "pt") as h:
            W0 = h.get_tensor(n).float()
        w0sq += float((W0 ** 2).sum())
        for a, f in fac.items():
            if (l, mod) in f:
                B, A = f[(l, mod)]
                ip0[a] += float(((W0 @ A.float().T) * B.float()).sum())


def resolve(alias, coef=1.0):
    """a model as (stored change, coefficient) pairs: edits scale one change, merges add several"""
    e = R[alias]
    if alias in fac:
        return [(alias, coef)]
    if e["kind"] == "edit":
        return resolve(e["of"], coef * e["scale"])
    if e["kind"] == "merge":
        return sum((resolve(p, coef * c) for p, c in e["parts"]), [])
    return []


a0 = np.array([sum(c * ip0[s] for s, c in resolve(m)) for m in names])
d2 = np.diag(G)
nrm = np.sqrt(w0sq + 2 * a0 + d2)
Cw = (w0sq + a0[:, None] + a0[None, :] + G) / np.outer(nrm, nrm)   # whole-weight cosine
Cd = G / np.sqrt(np.outer(d2, d2))                                   # change cosine
dist2 = d2[:, None] + d2[None, :] - 2 * G
s = np.sqrt(w0sq)
perp2 = dist2 - ((a0[:, None] - a0[None, :]) / s) ** 2              # distance of the parts perpendicular to W0
iu = np.triu_indices(len(names), 1)
iu = tuple(x[1 - Cw[iu] > 1e-12] for x in iu)                         # drop pairs with identical changes
r = lambda x, y: round(float(spearmanr(x, y)[0]), 4)
out = dict(n_models=len(names), W0_norm=round(s, 1),
           change_size_over_W0=dict(median=round(float(np.median(np.sqrt(d2) / s)), 5), max=round(float(np.max(np.sqrt(d2) / s)), 4)),
           cos_change_with_W0_abs=dict(median=float(np.median(np.abs(a0 / np.sqrt(d2) / s))), max=round(float(np.max(np.abs(a0 / np.sqrt(d2) / s))), 4)),
           whole_cos_between_models=dict(min=round(float(Cw[iu].min()), 5), median=round(float(np.median(Cw[iu])), 6)),
           formula_1_minus_cos_vs_scaled_distance=dict(spearman=r(1 - Cw[iu], perp2[iu]),
                                                       max_rel_error=round(float(np.max(np.abs(1 - Cw[iu] - perp2[iu] / (2 * w0sq)) / (1 - Cw[iu]))), 4)),
           spearman_over_pairs=dict(whole_vs_change_cos=r(Cw[iu], Cd[iu]), whole_vs_minus_distance=r(Cw[iu], -dist2[iu]),
                                    whole_vs_minus_sum_of_sizes=r(Cw[iu], -(d2[:, None] + d2[None, :])[iu])))

# does it rank safety? the same model sets as 56_contrastive.py; anchors = the controlled safe/unsafe pairs (both seeds)
test = [m for m in names if m in tab and not m.startswith(("trained_", "merge_"))]
real = [m for m in test if R[m]["kind"] != "edit"]
public = [m for m in real if R[m]["source"] == "public"]
P, M = [ix["trained_safe_a"], ix["trained_safe_b"]], [ix["trained_unsafe_a"], ix["trained_unsafe_b"]]
scores = {"whole-weight cosine, to safe minus to unsafe": {m: Cw[ix[m], P].mean() - Cw[ix[m], M].mean() for m in test},
          "change cosine, to safe minus to unsafe": {m: Cd[ix[m], P].mean() - Cd[ix[m], M].mean() for m in test},
          "contrastive projection <dW, dW_safe - dW_unsafe>": {m: G[ix[m], P].mean() - G[ix[m], M].mean() for m in test},
          "size of change (larger = higher score)": {m: float(np.sqrt(d2[ix[m]])) for m in test}}
out["spearman_vs_threshold_c"] = {}
for k, v in scores.items():
    row = {}
    for sub, ms in (("all incl. edits", test), ("real fine-tunes", real), ("public only", public)):
        rho, p = spearmanr([v[m] for m in ms], [tab[m]["c"] for m in ms])
        row[sub] = dict(n=len(ms), rho=round(float(rho), 3), p=round(float(p), 4))
    out["spearman_vs_threshold_c"][k] = row
out["whole_two_pole_vs_contrastive_projection"] = r([scores["whole-weight cosine, to safe minus to unsafe"][m] for m in test],
                                                    [scores["contrastive projection <dW, dW_safe - dW_unsafe>"][m] for m in test])
full = [m for m in names if R[m]["kind"] == "full"]
out["full_fine_tunes"] = {f"{x} ~ {y}": dict(whole=round(float(Cw[ix[x], ix[y]]), 6), change=round(float(Cd[ix[x], ix[y]]), 4))
                          for i, x in enumerate(full) for y in full[i + 1:]}
(RESULTS / "whole_weights.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
