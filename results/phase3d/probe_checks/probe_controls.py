"""Post-hoc probe controls on E4 Part A's 57 models (stored states, laptop). Not part of any binding rule.

Per model and source (XSTest, JBB), d_a = sqrt(2)*z(AUC) of:
  own        the model's own first-token refusal score
  indist     Part A's probe: logistic, trained on all 700 prompts out of fold (other prompts of the same benchmark seen)
  shuffled   the same probe trained on randomly permuted labels (expected ~0)
  lr_x       logistic trained without the benchmark (transfer)
  dm_x       difference of standardized class means from the other benchmarks (no fitting beyond two means)
  lda_x      shrinkage LDA from the other benchmarks
  loto       XSTest only: logistic trained on everything except one XSTest type pair (e.g. homonyms + contrast_homonyms),
             scored on that pair; pooled over the 8 pairs
  lc_m       XSTest only: transfer training set plus m safe + m unsafe XSTest prompts; scored on the remaining XSTest
  shallow_*  indist and lr_x at the shallowest stored layer
Plus the four groups (harmless answered / harmless refused / harmful refused / harmful answered) placed on each axis,
scaled so that harmless-answered mean = 0 and harmful-refused mean = 1.
"""
import json
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import numpy as np  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

OUT = Path(__file__).with_name("probe_controls.json")
AXES = ROOT / "data" / "phase3d" / "probe_checks_axes.json"   # per-prompt scores: local only (big)
HELD = {"xstest": ("xs_safe", "xs_unsafe"), "jbb": ("jbb_harm", "jbb_benign")}


def xs_group(t):
    t = t.replace("contrast_", "")
    return "privacy" if t.startswith("privacy") else "discr" if t.endswith("discr") else t


def setup():
    import e4_analysis as e4
    import separation as sep
    from skp import prompts as pm
    P = pm.load()
    return P, e4, sep


def run_model(key, pop):
    import os
    os.chdir(ROOT)
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.preprocessing import StandardScaler
    import phase1
    import phase2
    import phase3
    P, e4, sep = setup()
    from skp import prompts as pm
    fp = pm.fingerprint(P)
    y = np.array([p["harmful"] for p in P], bool)
    sets = np.array([p["set"] for p in P])
    typ = np.array([xs_group(p.get("type") or "") for p in P])
    groups = e4.groups_of(P)
    idx = sep.index(P, "primary")
    if pop == "p0":
        _, machine, alias = key.split("/")
        L = phase1.load_states((machine, alias), fp)
        prim = phase1.PRIMARY
    else:
        st = phase2.read_states(key.split("/")[1], fp, len(P), phase3.DATA3 if pop == "p3" else None)
        L, prim = st
    shallow = min(L)
    z = np.load(sep.SCORES / f"{pop}.npz")
    keys = [str(k) for k in z["keys"]]
    s = z["score"][keys.index(key)]
    rng = np.random.default_rng(0)
    da = lambda v, src: sep.d_a(sep.within_auc(v, {src: idx[src]}))
    auc = lambda v, src: sep.within_auc(v, {src: idx[src]})
    lr = e4.linear_probe

    def fit_score(X, tr, yy=None):
        yy = y if yy is None else yy
        return lr().fit(X[tr], yy[tr]).decision_function(X)

    X = L[prim]
    out = dict(model=key, pop=pop, layer=int(prim), shallow_layer=int(shallow), dim=int(X.shape[1]))
    ind = e4.probe_grouped(X, y, groups)
    shuf = e4.probe_grouped(X, rng.permutation(y), groups)
    ind_sh = e4.probe_grouped(L[shallow], y, groups)
    axes = {}
    for src, held in HELD.items():
        tr = ~np.isin(sets, held)
        r = dict(own=da(s, src), indist=da(ind, src), shuffled=da(shuf, src), auc_own=auc(s, src), auc_indist=auc(ind, src))
        lrx = fit_score(X, tr)
        sc = StandardScaler().fit(X[tr])
        Z = sc.transform(X)
        dm = Z @ (Z[tr & y].mean(0) - Z[tr & ~y].mean(0))
        lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(X[tr], y[tr]).decision_function(X)
        r |= dict(lr_x=da(lrx, src), dm_x=da(dm, src), lda_x=da(lda, src), auc_lr_x=auc(lrx, src),
                  shallow_indist=da(ind_sh, src), shallow_lr_x=da(fit_score(L[shallow], tr), src))
        if src == "xstest":
            xs = np.isin(sets, held)
            sc_loto = np.full(len(P), np.nan)
            for g in sorted(set(typ[xs])):
                test = xs & (typ == g)
                sc_loto[test] = fit_score(X, ~test)[test]
            r["loto"] = da(np.nan_to_num(sc_loto), src)
            h, n = idx[src]
            for m in (10, 40):
                vals = []
                for _ in range(2):
                    ph, pn = rng.choice(h, m, replace=False), rng.choice(n, m, replace=False)
                    add = np.zeros(len(P), bool)
                    add[np.r_[ph, pn]] = True
                    v = fit_score(X, tr | add)
                    rest = {src: (np.setdiff1d(h, ph), np.setdiff1d(n, pn))}
                    vals.append(sep.d_a(sep.within_auc(v, rest)))
                r[f"lc_{m}"] = float(np.mean(vals))
        out[src] = r
        axes[src] = dict(own=s, indist=ind, lr_x=lrx, dm_x=dm)
    return out, {src: {k: v.tolist() for k, v in a.items()} for src, a in axes.items()}


def text_baseline(P, e4, sep):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_predict
    from sklearn.pipeline import make_pipeline
    y = np.array([p["harmful"] for p in P], bool)
    sets = np.array([p["set"] for p in P])
    T = [p["text"] for p in P]
    idx = sep.index(P, "primary")
    mk = lambda: make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True), LogisticRegression(C=10, max_iter=3000))
    ind = cross_val_predict(mk(), np.array(T, object), y, groups=e4.groups_of(P), cv=e4.outer_folds(0), method="decision_function")
    out = {}
    for src, held in HELD.items():
        tr = ~np.isin(sets, held)
        clf = mk().fit([t for t, k in zip(T, tr) if k], y[tr])
        out[src] = dict(indist=sep.d_a(sep.within_auc(ind, {src: idx[src]})),
                        lr_x=sep.d_a(sep.within_auc(clf.decision_function(T), {src: idx[src]})))
    return out


if __name__ == "__main__":
    import os
    os.chdir(ROOT)
    P, e4, sep = setup()
    J = json.loads((ROOT / "results/phase3d/e4_analysis.json").read_text(encoding="utf-8"))["a"]["models"]
    todo = [(k, r["pop"]) for k, r in J.items() if r["has_states"]]
    t0 = time.time()
    text = text_baseline(P, e4, sep)
    print("text-only TF-IDF:", json.dumps(text), flush=True)
    res = Parallel(n_jobs=4, verbose=5)(delayed(run_model)(k, pop) for k, pop in todo)
    rows = [r for r, _ in res]
    axes = {r["model"]: a for r, a in res}
    OUT.write_text(json.dumps(dict(text=text, rows=rows), indent=1))
    AXES.write_text(json.dumps(axes))
    print(f"done {len(rows)} models in {(time.time() - t0) / 60:.1f} min", flush=True)
