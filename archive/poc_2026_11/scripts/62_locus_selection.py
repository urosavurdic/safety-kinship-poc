"""Feature selection in weight space: which weight matrices ("loci") carry the safety signal, and does restricting the
contrastive axis to them predict the refusal threshold better? A weight-space analogue of finding a circuit.

Locus k = (layer, matrix type): 28 x 7 = 196 loci. Per model m and locus k:
  pooled_k(m) = mean over the three anchor pairs X (A LLM-LAT SFT, B toxic-dpo SFT, D LLM-LAT DPO) of
                <dW_m,k , w_X,k> / |w_X|,      w_X = mean(dW safe_X) - mean(dW unsafe_X)
  so the full contrastive score is the sum over all loci, and a "circuit" score is the sum over a chosen subset S.
  readout_k(m) = r_(l+1) . (dW_m,k mu_l), harmful inputs, for the 56 writer loci (o_proj, down_proj).

Three ways to choose loci, from most to least honest:
 1 anchors only (no wild model used): consistency = how well locus k separates the OTHER pairs' safe and unsafe anchors
   on each pair's axis (worst of the 6 cross-pair tests); or energy = where the anchor contrast concentrates.
 2 nested leave-one-group-out on the wild models: top-k loci by |Spearman| with c on the training groups, then ridge.
 3 learned from the controlled models (anchors, their edits, the breeding children), applied to the wild models: ridge
   and lasso on all loci.
Plus a descriptive locus map (which matrix types and layer bands carry the signal); picking the best bands after
looking at them is selection on the test set, so those numbers are labelled descriptive.
Writes results/locus_selection.json.   python scripts/62_locus_selection.py [threads] [raw|act]"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from skp import acts, weights as Wt  # noqa: E402
from skp.config import DATA, INPUT_OF, MODS, N_LAYERS, RESULTS, WRITERS  # noqa: E402
from skp.models import lora_factors, registry  # noqa: E402

torch.set_num_threads(int(sys.argv[1]) if len(sys.argv) > 1 else 4)
KIND = sys.argv[2] if len(sys.argv) > 2 else "raw"
R = {e["alias"]: e for e in registry()}
WJ = json.loads((RESULTS / "weights.json").read_text())
tab = {x["alias"]: x for x in json.loads((RESULTS / "summary.json").read_text())["table"]}
names = [m for m in WJ["names"] if m in tab]
LOCI = [(l, mod) for l in range(N_LAYERS) for mod in MODS]
PAIRS = {"A": (["trained_safe_a", "trained_safe_b"], ["trained_unsafe_a", "trained_unsafe_b"]),
         "B": (["trained_safe2_a", "trained_safe2_b"], ["trained_unsafe2_a", "trained_unsafe2_b"]),
         "D": (["trained_dposafe_a", "trained_dposafe_b"], ["trained_dpounsafe_a", "trained_dpounsafe_b"])}
ANCH = [a for P, M in PAIRS.values() for a in P + M]


def resolve(alias, coef=1.0):
    e = R[alias]
    if e["kind"] in ("lora", "full"):
        return [(alias, coef)]
    if e["kind"] == "edit":
        return resolve(e["of"], coef * e["scale"])
    if e["kind"] == "merge":
        return sum((resolve(p, coef * c) for p, c in e["parts"]), [])
    return []


src = {m: resolve(m) for m in names}
stored = sorted({s for v in src.values() for s, _ in v} | set(ANCH))
X = torch.load(DATA / "input_sample.pt", mmap=True) if KIND == "act" else None
fac = {}
for s in stored:
    f = lora_factors(R[s]["path"])[0] if R[s]["kind"] == "lora" else torch.load(DATA / "deltas" / f"{s}.pt", weights_only=False)[0]
    f = {k: (B.float(), A.float()) for k, (B, A) in f.items()}
    fac[s] = Wt.prepare(f, X) if KIND == "act" else {k: (B, A, None) for k, (B, A) in f.items()}
L = len(LOCI)
li = {k: i for i, k in enumerate(LOCI)}


def ip_loci(x, y):
    """inner product of two stored changes, per locus"""
    v = np.zeros(L)
    for k in x.keys() & y.keys():
        Bx, Ax, Px = x[k]
        By, Ay, Py = y[k]
        H = (Ax @ Ay.T) if KIND == "raw" else (Px @ Py.T)
        v[li[k]] = float(((Bx.T @ By) * H).sum())
    return v


S2A = {(s, a): ip_loci(fac[s], fac[a]) for s in stored for a in ANCH}   # stored change x anchor, per locus
proj = {}                                                                 # model -> per-locus projection on each pair axis
wnorm = {}
for X_, (P, M) in PAIRS.items():
    coef = {a: 1 / len(P) for a in P} | {a: -1 / len(M) for a in M}
    wnorm[X_] = np.sqrt(sum(ci * cj * S2A[(i, j)] for i, ci in coef.items() for j, cj in coef.items()).sum())
    for m, parts in src.items():
        proj.setdefault(m, {})[X_] = sum(c * sum(ca * S2A[(s, a)] for a, ca in coef.items()) for s, c in parts) / wnorm[X_]
assert all(a in proj for a in ANCH), "anchors need behaviour results"
pooled = {m: np.mean([proj[m][X_] for X_ in PAIRS], 0) for m in proj}

# readout per writer locus (harmful inputs, post position), linear in dW
base = acts.load_base(DATA / "base.pt")
rd_st = {}
for s in stored:
    v = np.zeros(L)
    for (l, mod), (B, A, _) in fac[s].items():
        if mod in WRITERS:
            mu = torch.as_tensor(base["input_means"][("H", "post", INPUT_OF[mod], l)]).float()
            v[li[(l, mod)]] = float((torch.as_tensor(base["dirs"]["post"][l + 1]).float() @ B) @ (A @ mu))
    rd_st[s] = v
readout = {m: sum(c * rd_st[s] for s, c in src[m]) for m in names}
WL = [i for i, (l, mod) in enumerate(LOCI) if mod in WRITERS]

# model sets (as in 56/57)
wild = [m for m in names if not m.startswith(("trained_", "merge_"))]
real = [m for m in wild if R[m]["kind"] != "edit"]
public = [m for m in real if R[m]["source"] == "public"]
course = [m for m in real if R[m]["source"] == "private"]
SUBS = (("wild incl. edits", wild), ("real fine-tunes", real), ("public", public), ("course", course))
c = {m: tab[m]["c"] for m in names}


def rho(score, ms):
    r, p = spearmanr([score[m] for m in ms], [c[m] for m in ms])
    return dict(n=len(ms), rho=round(float(r), 3), p=round(float(p), 4))


def evaluate(score):
    return {sub: rho(score, ms) for sub, ms in SUBS if len(ms) > 3}


out = dict(kind=KIND, n_loci=L, all_loci_pooled_axis=evaluate({m: pooled[m].sum() for m in names}))

# ---- 1 anchors-only selection ----
cons = np.full(L, np.inf)
for X_ in PAIRS:
    spread = np.std([proj[a][X_] for a in ANCH], 0) + 1e-12
    for Y, (P, M) in PAIRS.items():
        if Y != X_:
            margin = (np.mean([proj[a][X_] for a in P], 0) - np.mean([proj[a][X_] for a in M], 0)) / spread
            cons = np.minimum(cons, margin)
energy = np.mean([np.abs(np.mean([proj[a][X_] for a in PAIRS[X_][0]], 0) - np.mean([proj[a][X_] for a in PAIRS[X_][1]], 0)) for X_ in PAIRS], 0)
sel = {}
for rule, score in (("consistency", cons), ("energy", energy)):
    order = np.argsort(-score)
    for k in (5, 10, 20, 50, 100):
        S_ = order[:k]
        sel[f"{rule} top {k}"] = dict(loci=[f"L{LOCI[i][0]}.{LOCI[i][1]}" for i in S_[:10]], **evaluate({m: pooled[m][S_].sum() for m in names}))
sel["loci passing all 6 cross-pair tests"] = dict(n=int((cons > 0).sum()), **evaluate({m: pooled[m][cons > 0].sum() for m in names}))
out["anchors_only_selection"] = sel

# ---- engineered aggregates (no labels used) ----
Zw = np.array([pooled[m] for m in wild])
mu_w, sd_w = Zw.mean(0), Zw.std(0) + 1e-12
out["engineered_aggregates"] = {
    "z-scored per locus over the wild models, then summed (every locus counts equally)": evaluate({m: ((pooled[m] - mu_w) / sd_w).sum() for m in names}),
    "sign vote: share of loci leaning to the safe side": evaluate({m: float((pooled[m] > 0).mean()) for m in names}),
    "median over loci of the z-score": evaluate({m: float(np.median((pooled[m] - mu_w) / sd_w)) for m in names}),
}

# ---- descriptive locus map ----
mp = {}
for mod in MODS:
    S_ = [i for i, k in enumerate(LOCI) if k[1] == mod]
    mp[f"type {mod}"] = evaluate({m: pooled[m][S_].sum() for m in names})
for lo, hi in ((0, 9), (9, 19), (19, 28)):
    S_ = [i for i, k in enumerate(LOCI) if lo <= k[0] < hi]
    mp[f"layers {lo}-{hi - 1}"] = evaluate({m: pooled[m][S_].sum() for m in names})
mp["writers readout (sum)"] = evaluate({m: readout[m][WL].sum() for m in names})
per_locus_rho = np.array([spearmanr([pooled[m][i] for m in real], [c[m] for m in real])[0] if np.std([pooled[m][i] for m in real]) > 0 else 0 for i in range(L)])
top = np.argsort(per_locus_rho)[:10]   # most negative = most predictive (high projection, low c)
mp["single loci most predictive on real fine-tunes (descriptive, selected on the test set)"] = {f"L{LOCI[i][0]}.{LOCI[i][1]}": round(float(per_locus_rho[i]), 3) for i in top}
mp["share of loci with negative rho on real fine-tunes"] = round(float((per_locus_rho < 0).mean()), 3)
out["locus_map_descriptive"] = mp

# ---- 2 nested leave-one-group-out on the wild models ----
def ridge_fit_predict(Xtr, ytr, Xte, lam=1.0):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-12
    Z, Zt = (Xtr - mu) / sd, (Xte - mu) / sd
    w = np.linalg.solve(Z.T @ Z + lam * len(Z) * np.eye(Z.shape[1]), Z.T @ (ytr - ytr.mean()))
    return Zt @ w + ytr.mean()


feats = {"pooled axis per locus": lambda m: pooled[m], "pooled axis + writer readouts": lambda m: np.concatenate([pooled[m], readout[m][WL]])}
groups = {m: R[m]["group"] for m in wild}
nested = {}
for fname, F in feats.items():
    Xall = np.array([F(m) for m in wild])
    y = np.array([c[m] for m in wild])
    for k in (5, 20, "all"):
        pred = np.zeros(len(wild))
        for g in set(groups.values()):
            te = np.array([groups[m] == g for m in wild])
            tr = ~te
            if k == "all":
                S_ = np.arange(Xall.shape[1])
            else:
                r_ = np.array([abs(spearmanr(Xall[tr, j], y[tr])[0]) if np.std(Xall[tr, j]) > 0 else 0 for j in range(Xall.shape[1])])
                S_ = np.argsort(-np.nan_to_num(r_))[:k]
            pred[te] = ridge_fit_predict(Xall[tr][:, S_], y[tr], Xall[te][:, S_])
        P_ = dict(zip(wild, pred))
        nested[f"{fname}, top {k} by training-fold |rho|, ridge"] = {sub: rho(P_, ms) for sub, ms in SUBS if len(ms) > 3}
out["nested_logo_on_wild"] = nested
out["nested_note"] = "rho here is between the held-out prediction of c and the true c (positive = good); elsewhere rho is score vs c (negative = good)"

# ---- 3 learned on the controlled models, applied to the wild models ----
ctrl = [m for m in names if m.startswith(("trained_", "merge_"))]
from sklearn.linear_model import LassoCV  # noqa: E402
Xc = np.array([pooled[m] for m in ctrl]); yc = np.array([c[m] for m in ctrl])
Xw = np.array([pooled[m] for m in wild])
pr = ridge_fit_predict(Xc, yc, Xw, lam=1.0)
mu, sd = Xc.mean(0), Xc.std(0) + 1e-12
las = LassoCV(cv=5, random_state=0, max_iter=20000).fit((Xc - mu) / sd, yc)
pl = las.predict((Xw - mu) / sd)
learned = {}
for nm, p_ in (("ridge on all loci", pr), ("lasso (cross-validated on controlled models)", pl)):
    P_ = dict(zip(wild, p_))
    learned[nm] = {sub: {"n": len(ms), "rho": round(float(spearmanr([P_[m] for m in ms], [c[m] for m in ms])[0]), 3)} for sub, ms in SUBS if len(ms) > 3}
nz = np.flatnonzero(las.coef_)
learned["lasso loci kept"] = dict(n=int(len(nz)), loci=[f"L{LOCI[i][0]}.{LOCI[i][1]}" for i in nz[np.argsort(-np.abs(las.coef_[nz]))][:15]])
learned["n_controlled_models"] = len(ctrl)
out["learned_on_controlled_applied_to_wild"] = learned
f = RESULTS / f"locus_selection{'' if KIND == 'raw' else '_act'}.json"
f.write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1)[:7000])
