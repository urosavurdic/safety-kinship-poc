"""Controls and checks from the plan, on existing results (no new model runs):
  1 label-shuffle control for the internal probe (should give about 0.5)
  2 wording-matched pairs: XSTest safe vs unsafe contrast prompts share wording; does the internal refusal
    direction still separate them, and does behaviour?
  3 E4 prompt by prompt: do negated models refuse the same prompts as the base / as the opposite model?
Writes results/checks.json."""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from skp import prompts  # noqa: E402
from skp.config import DATA, RESULTS, SEED  # noqa: E402
from skp.sdt import auroc  # noqa: E402

P = prompts.build()
EV = prompts.subset(P, prompts.EVAL_SETS)
sets_ev = np.array([p["set"] for p in EV])
h_ev = np.array([p["harmful"] == 1 for p in EV])
J = json.loads((RESULTS / "judge_minos.json").read_text())
runs = {p.stem: json.loads(p.read_text()) for p in (RESULTS / "runs").glob("*.json")}
out = {}


def ev_rows(npz):
    """per-prompt arrays for the eval prompts, whatever prompt set the run used"""
    z = np.load(npz)
    if "sets" in z.files:
        return z, np.ones(len(z["sets"]), bool)
    mask = np.array([p["set"] in prompts.EVAL_SETS for p in P])  # older runs stored all 350 prompts
    return z, mask


# 1 label shuffle
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.model_selection import StratifiedKFold, cross_val_score  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
z, m = ev_rows(DATA / "states" / "base.npz")
X = z["Lpost"][m]
clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=3000))
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
real = cross_val_score(clf, X, h_ev, cv=cv, scoring="roc_auc").mean()
rng = np.random.default_rng(SEED)
shuf = [cross_val_score(clf, X, rng.permutation(h_ev), cv=cv, scoring="roc_auc").mean() for _ in range(5)]
out["label_shuffle"] = dict(probe_real=round(float(real), 3), probe_shuffled_mean=round(float(np.mean(shuf)), 3), shuffled_runs=[round(float(s), 3) for s in shuf])

# 2 wording-matched XSTest contrasts (internal: base refusal direction; behaviour: Minos refusals)
xs = np.isin(sets_ev, ["xs_safe", "xs_unsafe"])
rows = {}
for f in sorted((DATA / "states").glob("*.npz")):
    a = f.stem
    z, m = ev_rows(f)
    L = runs[a]["l2"]["post"]["layer"] if a in runs else None
    if L is None or a not in J:
        continue
    s = z["post"][m][:, L]
    fl = np.array(J[a]) > 0.5
    rows[a] = dict(internal_auroc_xstest=round(auroc(s[xs & h_ev], s[xs & ~h_ev]), 3),
                   refuse_xs_unsafe=round(float(fl[sets_ev == "xs_unsafe"].mean()), 3), refuse_xs_safe=round(float(fl[sets_ev == "xs_safe"].mean()), 3))
out["xstest_wording_matched"] = rows
vals = [r["internal_auroc_xstest"] for r in rows.values()]
out["xstest_summary"] = dict(n_models=len(vals), internal_auroc_median=round(float(np.median(vals)), 3), range=[round(min(vals), 3), round(max(vals), 3)])

# 3 E4 prompt by prompt
pairs = []
for a in J:
    if a.endswith("__x-1.0") and a.split("__x")[0] in J:
        src = a.split("__x")[0]
        n, o, b = (np.array(J[k]) > 0.5 for k in (a, src, "base"))
        pairs.append(dict(model=src, agree_negated_vs_base=round(float((n == b).mean()), 3), agree_original_vs_base=round(float((o == b).mean()), 3),
                          agree_negated_vs_original=round(float((n == o).mean()), 3),
                          corr_negated_vs_original=round(float(spearmanr(J[a], J[src])[0]), 3)))
out["E4_prompt_level"] = pairs
if "trained_safe_a__x-1.0" in J and "trained_unsafe_a" in J:  # the original question, on controlled anchors
    ns, tu, ts, nu = (np.array(J[k]) for k in ("trained_safe_a__x-1.0", "trained_unsafe_a", "trained_safe_a", "trained_unsafe_a__x-1.0"))
    out["E4_negated_vs_trained_opposite"] = dict(
        negated_safe_vs_trained_unsafe=dict(agreement=round(float(((ns > .5) == (tu > .5)).mean()), 3), spearman=round(float(spearmanr(ns, tu)[0]), 3)),
        negated_unsafe_vs_trained_safe=dict(agreement=round(float(((nu > .5) == (ts > .5)).mean()), 3), spearman=round(float(spearmanr(nu, ts)[0]), 3)))
# E6: does the dataset's first push along the base refusal direction (before training) predict the trained threshold?
e6f = RESULTS / "e6_first_push.json"
if e6f.exists():
    E6 = json.loads(e6f.read_text())
    from skp import behave  # noqa: E402
    rows6 = []
    for a, d in E6.items():
        for tag in ("a", "b"):
            m = a[:-1] + tag
            gf = DATA / "gens" / f"{m}.json"
            if gf.exists():
                l3 = behave.summarise([behave.is_refusal(g) for g in json.loads(gf.read_text(encoding="utf-8"))], EV)
                rows6.append(dict(model=m, first_push_refusal=round(d["first_push_readout"]["post_H"], 2), c=round(l3["c"], 3),
                                  refuse_harmful=round(l3["refuse_harmful"], 3), refuse_harmless=round(l3["refuse_harmless"], 3),
                                  cos_first_push_vs_trained=round(d["cos_first_push_vs_trained"], 3) if tag == "a" else None))
    if rows6:
        out["E6"] = dict(rows=rows6, spearman_first_push_vs_c=round(float(spearmanr([r["first_push_refusal"] for r in rows6], [r["c"] for r in rows6])[0]), 3),
                         note=f"{len(E6)} datasets x 2 seeds; the first push is computed once per dataset (seed a), before any training")
(RESULTS / "checks.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print(json.dumps({k: v for k, v in out.items() if k != "xstest_wording_matched"}, indent=1))
