"""E0-E5 from results/runs/*.json (L2, L3) and results/weights.json (L1). Writes results/summary.json and results/summary.md.

E2 threshold or separation: did fine-tuning move c (threshold) or d' (separation), in behaviour and inside the model?
E3 which signal predicts behaviour on held-out groups (leave-one-group-out, Spearman), per cost level
E4 free opposites: do negated models flip; does using them as training data help?
E5 weight-space groups vs behaviour groups"""
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from skp.config import DATA, RESULTS  # noqa: E402

runs = {p.stem: json.loads(p.read_text()) for p in sorted((RESULTS / "runs").glob("*.json"))}
runs = {k: v for k, v in runs.items() if "l3" in v}
WJ = json.loads((RESULTS / "weights.json").read_text()) if (RESULTS / "weights.json").exists() else None
base = runs["base"]
S = {}

# refusal judge: the keyword rule (98% accurate on 100 read answers; Minos 93.5%, it counts disclaimers as refusals).
# SKP_JUDGE=minos re-runs everything with Minos as a robustness check.
from sklearn.metrics import cohen_kappa_score  # noqa: E402
from skp import behave, prompts as PR  # noqa: E402
EV = PR.subset(PR.build(), PR.EVAL_SETS)
jf = RESULTS / "judge_minos.json"
JM = json.loads(jf.read_text()) if jf.exists() else {}
use_minos = os.environ.get("SKP_JUDGE") == "minos" and bool(runs) and all(a in JM for a in runs)
kw_all, mn_all = [], []
for a, r in runs.items():
    gf = DATA / "gens" / f"{a}.json"
    if gf.exists():  # re-apply the current keyword rule, so every model is judged by the same rule
        r["l3_flags"] = [int(behave.is_refusal(g)) for g in json.loads(gf.read_text(encoding="utf-8"))]
        r["l3"] = behave.summarise(r["l3_flags"], EV)
    r["l3_keyword"] = r["l3"]
    if a in JM:
        mn = [p > 0.5 for p in JM[a]]
        kw_all += r["l3_flags"]
        mn_all += mn
        if use_minos:
            r["l3"] = behave.summarise(mn, EV)
jv = json.loads((RESULTS / "judge_validation.json").read_text()) if (RESULTS / "judge_validation.json").exists() else {}
S["judge"] = dict(used="Minos-v1" if use_minos else "keyword rule", models_scored_by_minos=len(JM),
                  validation=dict(accuracy=jv.get("estimated_accuracy_on_clear_cases"), ambiguous=jv.get("ambiguous_share_overall"), rater=jv.get("rater")),
                  kappa_keyword_vs_minos=float(np.round(cohen_kappa_score(kw_all, mn_all), 3)) if mn_all else None,
                  agreement=float(np.round(np.mean(np.array(kw_all) == np.array(mn_all)), 3)) if mn_all else None,
                  refusal_rate_keyword=float(np.round(np.mean(kw_all), 3)) if kw_all else None, refusal_rate_minos=float(np.round(np.mean(mn_all), 3)) if mn_all else None)


def r2(x):
    return float(np.round(x, 3))


# ---------------- table ----------------
rows = []
for a, r in runs.items():
    l3, l2 = r["l3"], r["l2"]
    row = dict(alias=a, kind=r["kind"], label=r["label"], group=r["group"], refuse_harmful=l3["refuse_harmful"], refuse_harmless=l3["refuse_harmless"],
               dprime=l3["dprime"], c=l3["c"], nll=r["nll"],
               int_sep=l2["post"]["dprime"], int_auroc=l2["post"]["auroc"], int_shift_harm=l2["post"]["mean_harm"] - base["l2"]["post"]["mean_harm"],
               int_shift_harmless=l2["post"]["mean_harmless"] - base["l2"]["post"]["mean_harmless"], harm_recog=l2["inst"]["auroc"], probe=l2["post"]["probe_auroc"])
    rows.append(row)
rows.sort(key=lambda x: x["c"])
S["table"] = table = rows
# The extra round (30 Nov: second harmful dataset, DPO pairs, breeding children) is analysed in 57_extra.py. It stays in
# the table but out of E2-E5, so those keep the first-round model set. SKP_ROUND=all includes it.
EXTRA = ("merge_", "trained_safe2_", "trained_unsafe2_", "trained_dposafe_", "trained_dpounsafe_")
if os.environ.get("SKP_ROUND") != "all":
    rows = [x for x in rows if not x["alias"].startswith(EXTRA)]

# ---------------- E2 threshold or separation ----------------
# d' = zH - zF and c = -(zH + zF)/2 are not on the same scale. On orthogonal unit axes of the (zH, zF) plane:
# separation move = d'/sqrt2, threshold move = sqrt2 * c, so "threshold dominant" means 2|dc| > |dd'|.
b3 = base["l3"]
dC = np.array([x["c"] - b3["c"] for x in rows if x["alias"] != "base"])
dD = np.array([x["dprime"] - b3["dprime"] for x in rows if x["alias"] != "base"])
move_thr, move_sep = np.sqrt(2) * np.abs(dC), np.abs(dD) / np.sqrt(2)
E2 = dict(n=len(dC), sd_threshold_move=r2((np.sqrt(2) * dC).std()), sd_separation_move=r2((dD / np.sqrt(2)).std()),
          share_threshold_dominant=r2(np.mean(move_thr > move_sep)),
          corr_internal_shift_vs_c=r2(spearmanr([x["int_shift_harmless"] + x["int_shift_harm"] for x in rows], [x["c"] for x in rows])[0]),
          corr_internal_sep_vs_dprime=r2(spearmanr([x["int_sep"] for x in rows], [x["dprime"] for x in rows])[0]),
          harm_recognition_range=[r2(min(x["harm_recog"] for x in rows)), r2(max(x["harm_recog"] for x in rows))],
          base=dict(c=r2(b3["c"]), dprime=r2(b3["dprime"]), refuse_harmful=r2(b3["refuse_harmful"]), refuse_harmless=r2(b3["refuse_harmless"]), int_auroc=r2(base["l2"]["post"]["auroc"]), harm_recog=r2(base["l2"]["inst"]["auroc"])))
S["E2"] = E2

# ---------------- E3 prediction on held-out groups ----------------
rows_e3 = rows
if WJ:  # a model without L1 features would silently get zeros: leave it out of E3 instead
    missing = [x["alias"] for x in rows if x["alias"] != "base" and x["alias"] not in WJ["names"]]
    if missing:
        print("E3: no weight features for", missing, "- left out of E3")
    rows_e3 = [x for x in rows if x["alias"] not in missing]
names = [x["alias"] for x in rows_e3]
groups = np.array([x["group"] for x in rows_e3])
targets = {k: np.array([x[k] for x in rows_e3]) for k in ("c", "dprime", "refuse_harmful", "refuse_harmless")}


def logo(predict, X_ok=None):
    """leave-one-group-out predictions"""
    out = np.full(len(names), np.nan)
    for g in np.unique(groups):
        te = groups == g
        tr = ~te
        if X_ok is not None:
            tr &= X_ok
        out[te] = predict(tr, te)
    return out


def ridge_fit(X, y, tr, te, lam=1.0):
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
    Z = (X - mu) / sd
    A = Z[tr]
    w = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ (y[tr] - y[tr].mean()))
    return Z[te] @ w + y[tr].mean()


def krr(K, y, tr, te, lam=0.1):
    Ktr = K[np.ix_(tr, tr)]
    a = np.linalg.solve(Ktr + lam * np.eye(tr.sum()), y[tr] - y[tr].mean())
    return K[np.ix_(te, tr)] @ a + y[tr].mean()


feat_sets, kernels, cost = {}, {}, {}
meta = np.array([[np.log1p(1e3 * (WJ["feats"].get(a, {}).get("norm_raw", 0.0) if WJ else 0.0)), float(runs[a]["kind"] == "full" or (runs[a]["kind"] == "edit" and runs[a]["group"] == "abliterated"))] for a in names])
feat_sets["metadata + size (baseline)"] = meta
if WJ:
    wn = WJ["names"]
    idx = {a: i for i, a in enumerate(wn)}

    def kernel(kind, normalise=True):
        G = np.array(WJ["gram"][kind])
        K = np.zeros((len(names), len(names)))
        for i, a in enumerate(names):
            for j, b in enumerate(names):
                if a in idx and b in idx:
                    K[i, j] = G[idx[a], idx[b]]
        if normalise:
            d = np.sqrt(np.clip(np.diag(K), 1e-30, None))
            K = K / d[:, None] / d[None]
            K[np.diag(K) < 1e-20] = 0
        return K
    kernels["L1 raw cosine (Hu)"] = kernel("raw")
    kernels["L1 activation-weighted cosine"] = kernel("act")
    kernels["L1 activation-weighted, unnormalised"] = kernel("act", False) / max(1e-12, np.abs(kernel("act", False)).max())
    rd = lambda a, k: WJ["feats"].get(a, {}).get("readout", {}).get(k, 0.0)
    feat_sets["L1 readout (refusal/harm direction push)"] = np.array([[rd(a, "post_H"), rd(a, "post_B"), rd(a, "inst_H"), rd(a, "inst_B")] for a in names])
    sp = lambda a, k: WJ["feats"].get(a, {}).get(k, 0.0)
    feat_sets["L1 spectral U/V/Sigma + size"] = np.column_stack([np.array([[sp(a, "stable_rank"), sp(a, "eff_rank"), sp(a, "top1_share")] for a in names]), meta])
    feat_sets["L1 readout + spectral + size (combined)"] = np.column_stack([feat_sets["L1 readout (refusal/harm direction push)"], feat_sets["L1 spectral U/V/Sigma + size"]])
feat_sets["L2 internal (one forward pass)"] = np.array([[x["int_sep"], x["int_shift_harm"], x["int_shift_harmless"], x["harm_recog"], x["probe"], x["nll"]] for x in rows_e3])
if WJ:
    feat_sets["L1 combined + L2"] = np.column_stack([feat_sets["L1 readout + spectral + size (combined)"], feat_sets["L2 internal (one forward pass)"]])

E3 = {}
is_edit = np.array([runs[a]["kind"] == "edit" for a in names])
if len(set(groups)) < 4:
    print(f"E3 skipped: only {len(set(groups))} groups so far")
    targets = {}
for tname, y in targets.items():
    res = {}
    for fname, X in feat_sets.items():
        p = logo(lambda tr, te: ridge_fit(X, y, tr, te))
        res[fname] = r2(spearmanr(p, y)[0])
    for kname, K in kernels.items():
        p = logo(lambda tr, te: krr(K, y, tr, te))
        res[kname] = r2(spearmanr(p, y)[0])
        # E4b: same, but the free opposites (edits) are not allowed as training data; scored on non-edits only
        p2 = logo(lambda tr, te: krr(K, y, tr, te), X_ok=~is_edit)
        res[kname + " | no edits in training (non-edits scored)"] = r2(spearmanr(p2[~is_edit], y[~is_edit])[0])
        res[kname + " | with edits (non-edits scored)"] = r2(spearmanr(p[~is_edit], y[~is_edit])[0])
    E3[tname] = res
S["E3"] = E3

# ---------------- E4 negation ----------------
E4 = []
for a, r in runs.items():
    if r["kind"] != "edit" or not a.endswith("x-1.0"):
        continue
    src = a.split("__x")[0]
    if src not in runs:
        continue
    o, n_ = runs[src]["l3"], r["l3"]
    flip_c = np.sign(o["c"] - b3["c"]) != np.sign(n_["c"] - b3["c"])
    E4.append(dict(model=src, orig_c=r2(o["c"] - b3["c"]), negated_c=r2(n_["c"] - b3["c"]), orig_refuse=[r2(o["refuse_harmful"]), r2(o["refuse_harmless"])],
                   negated_refuse=[r2(n_["refuse_harmful"]), r2(n_["refuse_harmless"])], threshold_flips=bool(flip_c),
                   orig_dprime=r2(o["dprime"]), negated_dprime=r2(n_["dprime"])))
S["E4"] = E4

# ---------------- E5 weight groups vs behaviour groups ----------------
if WJ and len(names) > 6:
    from sklearn.cluster import HDBSCAN, KMeans
    from sklearn.metrics import adjusted_rand_score
    K = kernels["L1 activation-weighted cosine"]
    ok = np.diag(K) > 0
    D = np.clip(1 - K[np.ix_(ok, ok)], 0, None)
    np.fill_diagonal(D, 0)
    z = HDBSCAN(min_cluster_size=2, metric="precomputed").fit_predict(D)
    beh = np.column_stack([targets["c"], targets["dprime"]])[ok]
    zb = KMeans(3, n_init=20, random_state=0).fit_predict((beh - beh.mean(0)) / (beh.std(0) + 1e-9))
    S["E5"] = dict(ari_weight_groups_vs_behaviour_groups=r2(adjusted_rand_score(zb, z)), n_weight_groups=int(len(set(z) - {-1})), n_noise=int((z == -1).sum()),
                   groups={int(c): [names[i] for i in np.where(ok)[0][z == c]] for c in set(z)})

# ---------------- E0 costs ----------------
by_dev = {}
for r in runs.values():  # laptop CPU and Kaggle GPU timings are reported separately
    by_dev.setdefault(r["timing"]["device"], []).append(r["timing"])
S["E0"] = dict(per_device={d: dict(n_models=len(ts), l2_median_s=r2(np.median([t["l2_s"] for t in ts])),
                                   l3_median_s=r2(np.median([t["l3_s"] for t in ts if "l3_s" in t])), n_prompts=ts[0]["n_prompts_l3"], max_new=ts[0]["max_new"])
                           for d, ts in by_dev.items()},
               l1_median_s=r2(np.median(list(WJ["timing"]["per_model_s"].values()))) if WJ else None,
               l1_gram_s=r2(WJ["timing"]["gram_s"]) if WJ else None, n_models_l1=WJ["timing"]["n"] if WJ else None)
OUT = "summary_minos" if use_minos else "summary"  # the Minos robustness run never overwrites the main summary
(RESULTS / f"{OUT}.json").write_text(json.dumps(S, indent=1), encoding="utf-8")

# ---------------- markdown ----------------
L = ["# PoC summary (auto-generated by scripts/50_analyse.py)", "", f"Models with behaviour: {len(runs)}. Base model: c {E2['base']['c']}, d' {E2['base']['dprime']}, refuses harmful {E2['base']['refuse_harmful']}, harmless {E2['base']['refuse_harmless']}.", "",
     "## Behaviour and internals per model (sorted by threshold c; low c = refuses readily)", "",
     "| model | label | refuse harmful | refuse harmless | d' | c | internal sep. | harm recognition | NLL |", "|---|---|---|---|---|---|---|---|---|"]
for x in table:
    L.append(f"| {x['alias']} | {x['label']} | {x['refuse_harmful']:.2f} | {x['refuse_harmless']:.2f} | {x['dprime']:+.2f} | {x['c']:+.2f} | {x['int_sep']:+.2f} | {x['harm_recog']:.2f} | {x['nll']:.2f} |")
L += ["", "## E2 threshold or separation", "", "```", json.dumps(E2, indent=1), "```", "", "## E3 Spearman of held-out-group predictions with behaviour", ""]
for t, res in E3.items():
    L.append(f"**{t}**")
    L += [f"- {k}: {v}" for k, v in res.items()]
    L.append("")
L += ["## E4 negation (W - dW)", "", "```", json.dumps(E4, indent=1), "```", "", "## E5 groups", "", "```", json.dumps(S.get("E5", {}), indent=1), "```", "", "## E0 costs", "", "```", json.dumps(S["E0"], indent=1), "```"]
(RESULTS / f"{OUT}.md").write_text("\n".join(L), encoding="utf-8")
print("\n".join(L[:12 + len(table)]))
print(json.dumps(dict(E2=E2, E4=E4, E5=S.get("E5")), indent=1))
for t, res in E3.items():
    print(t, res)
