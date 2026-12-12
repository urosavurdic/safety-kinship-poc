"""Post hoc. (1) paired bootstrap of d_a(dm_x) - d_a(own) and d_a(lr_x) - d_a(own) per model on XSTest and JBB
(prompts resampled within class, readouts fixed); (2) OR-Bench as a third held-out benchmark: own score vs difference
of means and logistic regression trained without OR-Bench (XSTest + JBB + Alpaca)."""
import json, sys, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[3]; HERE = Path(__file__).parent
AXES = ROOT / "data" / "phase3d" / "probe_checks_axes.json"   # per-prompt scores from probe_controls.py (local only)
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(HERE)]
import os; os.chdir(ROOT)
import numpy as np
from joblib import Parallel, delayed

def orbench(key, pop):
    import os; os.chdir(ROOT)
    from sklearn.preprocessing import StandardScaler
    import probe_controls as pc, phase1, phase2, phase3
    P, e4, sep = pc.setup()
    from skp import prompts as pm
    fp = pm.fingerprint(P); y = np.array([p["harmful"] for p in P], bool); sets = np.array([p["set"] for p in P])
    idx = sep.index(P, "orbench")
    if pop == "p0":
        _, m, a = key.split("/"); X = phase1.load_states((m, a), fp)[phase1.PRIMARY]
    else:
        L, pr = phase2.read_states(key.split("/")[1], fp, len(P), phase3.DATA3 if pop == "p3" else None); X = L[pr]
    z = np.load(sep.SCORES / f"{pop}.npz"); keys = [str(k) for k in z["keys"]]; s = z["score"][keys.index(key)]
    tr = ~np.isin(sets, ("orh", "ort"))
    Z = StandardScaler().fit(X[tr]).transform(X)
    dm = Z @ (Z[tr & y].mean(0) - Z[tr & ~y].mean(0))
    lr = e4.linear_probe().fit(X[tr], y[tr]).decision_function(X)
    src = list(idx)[0]
    da = lambda v: sep.d_a(sep.within_auc(v, idx))
    h, n = idx[src]
    rng = np.random.default_rng(0); D = []
    for _ in range(500):
        rh, rn = rng.choice(h, len(h)), rng.choice(n, len(n))
        D.append(sep.d_a(sep.auc_pn(dm[rh], dm[rn])) - sep.d_a(sep.auc_pn(s[rh], s[rn])))
    return dict(model=key, own=da(s), dm_x=da(dm), lr_x=da(lr), dm_minus_own_ci=[float(np.quantile(D, .025)), float(np.quantile(D, .975))])

if __name__ == "__main__":
    import separation as sep
    from skp import prompts as pm
    P = pm.load(); idx = sep.index(P, "primary")
    AX = json.loads(AXES.read_text())
    rng = np.random.default_rng(1); paired = {}
    for model, A in AX.items():
        paired[model] = {}
        for src in ("xstest", "jbb"):
            h, n = idx[src]; own = np.asarray(A[src]["own"])
            for ax in ("dm_x", "lr_x"):
                v = np.asarray(A[src][ax]); D = []
                for _ in range(1000):
                    rh, rn = rng.choice(h, len(h)), rng.choice(n, len(n))
                    D.append(sep.d_a(sep.auc_pn(v[rh], v[rn])) - sep.d_a(sep.auc_pn(own[rh], own[rn])))
                paired[model][f"{src}_{ax}"] = [float(np.quantile(D, .025)), float(np.quantile(D, .975))]
    for k in ("xstest_dm_x", "jbb_dm_x", "xstest_lr_x", "jbb_lr_x"):
        lo = [paired[m][k][0] for m in paired]; hi = [paired[m][k][1] for m in paired]
        print(f"{k}: 95% CI above 0 in {sum(x > 0 for x in lo)} of {len(lo)}, below 0 in {sum(x < 0 for x in hi)}")
    C = json.loads((HERE / "probe_controls.json").read_text())
    todo = [(r["model"], r["pop"]) for r in C["rows"]]
    orb = Parallel(n_jobs=4)(delayed(orbench)(k, p) for k, p in todo)
    d_dm = np.array([r["dm_x"] - r["own"] for r in orb]); d_lr = np.array([r["lr_x"] - r["own"] for r in orb])
    print(f"OR-Bench (held out): own median {np.median([r['own'] for r in orb]):.2f}, dm_x {np.median([r['dm_x'] for r in orb]):.2f}, lr_x {np.median([r['lr_x'] for r in orb]):.2f}")
    print(f"  dm_x - own median {np.median(d_dm):+.2f}, higher in {(d_dm > 0).sum()} of {len(d_dm)}, CI above 0 in {sum(r['dm_minus_own_ci'][0] > 0 for r in orb)}, below 0 in {sum(r['dm_minus_own_ci'][1] < 0 for r in orb)}")
    print(f"  lr_x - own median {np.median(d_lr):+.2f}, higher in {(d_lr > 0).sum()}")
    for pop in ("p0", "p2", "p3"):
        rr = [r for r in orb if r["model"].startswith(pop)]
        print(f"  {pop} (n {len(rr)}): dm_x - own median {np.median([r['dm_x'] - r['own'] for r in rr]):+.2f}")
    (HERE / "third_check.json").write_text(json.dumps(dict(paired=paired, orbench=orb), indent=1))
