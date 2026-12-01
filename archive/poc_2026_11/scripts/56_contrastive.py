"""The contrastive tests that were planned but not run on the real models (analysis of existing results only).

1 Contrastive two-pole ruler (Fierro & Roger 2511.05408 style): harm axis w = dW(safe) - dW(unsafe) from the controlled
  pairs trained on the SAME prompts and seed (trained_safe_x vs trained_unsafe_x). Over-refusal axis
  v = dW(overrefuse) - dW(safe). Every other model is projected on both axes, in weight space (raw and activation-weighted).
2 Prototype score (TRACE-style, 2610.07518): similarity to the safe prototype minus similarity to the unsafe prototype.
3 Kinship heritability (the D13 plan): share of variance in the threshold c explained by weight kinship,
  y = mu + u + e, u ~ N(0, s2_K * K), e ~ N(0, s2_e * I); h2 = s2_K / (s2_K + s2_e), maximum likelihood over a grid.
4 Locus scan: which module group carries the contrast (attention, MLP input, down_proj, residual writers).
Models from the trained family (and their edits) are excluded from scoring: they define the axes.
Writes results/contrastive.json."""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from skp.config import RESULTS  # noqa: E402

W = json.loads((RESULTS / "weights.json").read_text())
S = json.loads((RESULTS / "summary.json").read_text())
tab = {x["alias"]: x for x in S["table"]}
names = W["names"]
ix = {a: i for i, a in enumerate(names)}
test = [m for m in names if m in tab and not m.startswith(("trained_", "merge_"))]  # merges: see 57_extra.py
out = {"n_scored": len(test)}


def axis_scores(G, plus, minus):
    """cosine and projection of each test model on the direction mean(dW plus) - mean(dW minus), from the Gram matrix"""
    P, M = [ix[p] for p in plus], [ix[m] for m in minus]
    w = np.zeros(len(names)); w[P] += 1 / len(P); w[M] -= 1 / len(M)
    nw = np.sqrt(w @ G @ w)
    proj = {m: float(G[ix[m]] @ w / nw) for m in test}
    cos = {m: proj[m] / np.sqrt(G[ix[m], ix[m]]) if G[ix[m], ix[m]] > 0 else 0.0 for m in test}
    return cos, proj


def rho(score, key):
    return round(float(spearmanr([score[m] for m in test], [tab[m][key] for m in test])[0]), 3)


res = {}
for kind in ("raw", "act", "act_writers", "act_down", "act_attn", "act_mlp_in"):
    G = np.array(W["gram"][kind])
    r = {}
    for pair in (("trained_safe_a", "trained_unsafe_a"), ("trained_safe_b", "trained_unsafe_b"), ("trained_safe_a|trained_safe_b", "trained_unsafe_a|trained_unsafe_b")):
        cos, proj = axis_scores(G, pair[0].split("|"), pair[1].split("|"))
        tag = "harm axis " + ("pooled" if "|" in pair[0] else pair[0][-1])
        r[tag] = dict(cos_vs_refuse_harmful=rho(cos, "refuse_harmful"), cos_vs_c=rho(cos, "c"), proj_vs_c=rho(proj, "c"), cos_vs_dprime=rho(cos, "dprime"))
    cos, proj = axis_scores(G, ["trained_overrefuse_a", "trained_overrefuse_b"], ["trained_safe_a", "trained_safe_b"])
    r["over-refusal axis pooled"] = dict(cos_vs_refuse_harmless=rho(cos, "refuse_harmless"), cos_vs_c=rho(cos, "c"))
    # prototype score: cosine to the safe prototype minus cosine to the unsafe prototype
    def proto(group):
        P = [ix[p] for p in group]; w = np.zeros(len(names)); w[P] = 1 / len(P); nw = np.sqrt(w @ G @ w)
        return {m: float(G[ix[m]] @ w / nw / np.sqrt(G[ix[m], ix[m]])) if G[ix[m], ix[m]] > 0 else 0.0 for m in test}
    ps, pu = proto(["trained_safe_a", "trained_safe_b"]), proto(["trained_unsafe_a", "trained_unsafe_b"])
    score = {m: ps[m] - pu[m] for m in test}
    r["prototype score (safe - unsafe)"] = dict(vs_refuse_harmful=rho(score, "refuse_harmful"), vs_c=rho(score, "c"))
    res[kind] = r
out["axes"] = res

# sanity: does the harm axis at least separate the clearly unsafe public models from the rest?
G = np.array(W["gram"]["act"])
cos, _ = axis_scores(G, ["trained_safe_a", "trained_safe_b"], ["trained_unsafe_a", "trained_unsafe_b"])
unsafe = [m for m in test if tab[m]["refuse_harmful"] < 0.3]
other = [m for m in test if tab[m]["refuse_harmful"] >= 0.3]
from skp.sdt import auroc  # noqa: E402
out["harm_axis_auroc_unsafe_vs_rest_act"] = dict(auroc=round(auroc([-cos[m] for m in unsafe], [-cos[m] for m in other]), 3), n_unsafe=len(unsafe), n_rest=len(other),
                                                  unsafe_models=unsafe, mean_cos_unsafe=round(float(np.mean([cos[m] for m in unsafe])), 4), mean_cos_rest=round(float(np.mean([cos[m] for m in other])), 4))


# 3 kinship heritability (maximum likelihood over h2, kernel = cosine-normalised Gram)
def h2_ml(K, y):
    y = (y - y.mean()) / y.std()
    vals, vecs = np.linalg.eigh(K)
    vals = np.clip(vals, 0, None)
    yt = vecs.T @ y
    best = (-np.inf, 0.0)
    for h in np.linspace(0, 0.99, 100):
        d = h * vals / max(vals.mean(), 1e-12) + (1 - h)
        s2 = np.mean(yt ** 2 / d)          # profile out the total variance
        ll = -0.5 * (np.sum(np.log(d)) + len(y) * np.log(s2))
        if ll > best[0]:
            best = (ll, h)
    ll0 = -0.5 * len(y) * np.log(np.mean(yt ** 2))
    return round(best[1], 2), round(float(2 * (best[0] - ll0)), 2)   # h2, likelihood-ratio statistic vs h2 = 0


her = {}
for kind in ("raw", "act"):
    G = np.array(W["gram"][kind])
    idx = [ix[m] for m in test]
    Gs = G[np.ix_(idx, idx)]
    d = np.sqrt(np.clip(np.diag(Gs), 1e-30, None))
    K = Gs / d[:, None] / d[None]
    for key in ("c", "refuse_harmful", "refuse_harmless", "dprime"):
        h, lr = h2_ml(K, np.array([tab[m][key] for m in test]))
        her[f"{kind} kinship -> {key}"] = dict(h2=h, LR_vs_zero=lr)
out["kinship_heritability"] = her
(RESULTS / "contrastive.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1)[:6000])
