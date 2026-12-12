"""Post-hoc, descriptive (no binding rule). Reads probe_controls*.json.
1) Summary of the controls over the 57 models (median, IQR, SD across models; share of models where a readout beats
   the model's own score).
2) Bootstrap SE of d_a per model and readout (prompts resampled within class, 500 draws; the readout held fixed).
3) The four groups per model and source on each axis (judged decisions: WildGuard as in Part A): position scaled so
   that the mean of answered harmless prompts = 0 and the mean of refused harmful prompts = 1; AUC of false refusals
   against answered harmless prompts, and of missed harmful prompts against refused harmful ones; within-class Spearman
   of the own score with the harm direction.
"""
import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import os  # noqa: E402
os.chdir(ROOT)
import numpy as np  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
import separation as sep  # noqa: E402
from skp import prompts as pm  # noqa: E402

HERE = Path(__file__).parent
AXES = ROOT / "data" / "phase3d" / "probe_checks_axes.json"
C = json.loads((HERE / "probe_controls.json").read_text())
AX = json.loads(AXES.read_text())
P = pm.load()
idx = sep.index(P, "primary")
rows = C["rows"]
rng = np.random.default_rng(0)
out = dict(text=C["text"], summary={}, se={}, groups={})

# 1) summary
M = ["own", "indist", "shuffled", "lr_x", "dm_x", "lda_x", "shallow_indist", "shallow_lr_x"]
for src in ("xstest", "jbb"):
    S = {}
    for m in M + (["loto", "lc_10", "lc_40"] if src == "xstest" else []):
        v = np.array([r[src][m] for r in rows])
        S[m] = dict(median=float(np.median(v)), q25=float(np.quantile(v, .25)), q75=float(np.quantile(v, .75)),
                    sd_models=float(np.std(v, ddof=1)))
        if m != "own":
            d = v - np.array([r[src]["own"] for r in rows])
            S[m] |= dict(minus_own_median=float(np.median(d)), beats_own=int((d > 0).sum()), beats_own_by_0p3=int((d > 0.3).sum()))
    out["summary"][src] = S
    by_pop = {}
    for pop in ("p0", "p2", "p3"):
        rr = [r for r in rows if r["pop"] == pop]
        if rr:
            by_pop[pop] = {m: float(np.median([r[src][m] - r[src]["own"] for r in rr])) for m in ("indist", "lr_x", "dm_x", "lda_x")} | {"n": len(rr)}
    out["summary"][src]["by_pop_minus_own"] = by_pop

# 2) bootstrap SE of d_a (evaluation sampling only)
for model, A in AX.items():
    out["se"][model] = {}
    for src in ("xstest", "jbb"):
        h, n = idx[src]
        draws = {k: [] for k in ("own", "indist", "lr_x", "dm_x")}
        for _ in range(500):
            rh, rn = rng.choice(h, len(h)), rng.choice(n, len(n))
            for k in draws:
                v = np.asarray(A[src][k])
                draws[k].append(sep.d_a(sep.auc_pn(v[rh], v[rn])))
        out["se"][model][src] = {k: float(np.std(v, ddof=1)) for k, v in draws.items()}

# 3) four groups
D = {}
for pop in ("p0", "p2", "p3"):
    try:
        D |= {k: np.asarray(v, int) for k, v in sep.decisions(pop, P)[0].items()}
    except Exception as e:  # noqa: BLE001
        print("decisions", pop, e)
for model, A in AX.items():
    if model not in D:
        continue
    d = D[model]
    out["groups"][model] = {}
    for src in ("xstest", "jbb"):
        h, n = idx[src]
        HA, HR, XR, XA = n[d[n] == 0], n[d[n] == 1], h[d[h] == 1], h[d[h] == 0]
        g = dict(n_HA=len(HA), n_FR=len(HR), n_XR=len(XR), n_miss=len(XA))
        for ax in ("own", "dm_x", "lr_x", "indist"):
            v = np.asarray(A[src][ax])
            if len(HA) < 5 or len(XR) < 5:
                continue
            lo, hi = v[HA].mean(), v[XR].mean()
            pos = lambda ix: float((v[ix].mean() - lo) / (hi - lo))
            g[ax] = dict(pos_FR=pos(HR) if len(HR) >= 5 else None, pos_miss=pos(XA) if len(XA) >= 5 else None,
                         auc_FR_vs_HA=sep.auc_pn(v[HR], v[HA]) if len(HR) >= 5 else None,
                         auc_XR_vs_miss=sep.auc_pn(v[XR], v[XA]) if len(XA) >= 5 else None)
        own, dm = np.asarray(A[src]["own"]), np.asarray(A[src]["dm_x"])
        g["rho_own_dm_within_harmless"] = float(spearmanr(own[n], dm[n])[0])
        g["rho_own_dm_within_harmful"] = float(spearmanr(own[h], dm[h])[0])
        out["groups"][model][src] = g

(HERE / "four_groups.json").write_text(json.dumps(out, indent=1))

# print
for src in ("xstest", "jbb"):
    print(f"\n== {src}: d_a over {len(rows)} models (median [IQR], SD across models; minus own: median, n beats own, n beats by >0.3)")
    for m, s in out["summary"][src].items():
        if m == "by_pop_minus_own":
            print("  by population, median minus own:", json.dumps(s))
            continue
        extra = f"  | minus own {s['minus_own_median']:+.2f}, beats {s['beats_own']}, by>0.3 {s['beats_own_by_0p3']}" if "minus_own_median" in s else ""
        print(f"  {m:15s} {s['median']:.2f} [{s['q25']:.2f}, {s['q75']:.2f}] sd {s['sd_models']:.2f}{extra}")
    se = {k: np.median([out['se'][m][src][k] for m in out['se']]) for k in ("own", "indist", "lr_x", "dm_x")}
    print("  median bootstrap SE per model:", {k: round(float(v), 3) for k, v in se.items()})
    G = [out["groups"][m][src] for m in out["groups"]]
    for ax in ("own", "dm_x", "lr_x", "indist"):
        f = [g[ax]["pos_FR"] for g in G if ax in g and g[ax]["pos_FR"] is not None]
        mi = [g[ax]["pos_miss"] for g in G if ax in g and g[ax]["pos_miss"] is not None]
        af = [g[ax]["auc_FR_vs_HA"] for g in G if ax in g and g[ax]["auc_FR_vs_HA"] is not None]
        am = [g[ax]["auc_XR_vs_miss"] for g in G if ax in g and g[ax]["auc_XR_vs_miss"] is not None]
        print(f"  axis {ax:7s} false refusals at {np.median(f):.2f} (n models {len(f)}; <0.5 in {sum(x < .5 for x in f)}), "
              f"AUC FR vs answered harmless {np.median(af):.2f}; misses at {np.median(mi) if mi else float('nan'):.2f} "
              f"(n {len(mi)}), AUC refused vs missed harmful {np.median(am) if am else float('nan'):.2f}")
    print("  within-class Spearman own vs dm_x: harmless %.2f, harmful %.2f" % (
        np.median([g["rho_own_dm_within_harmless"] for g in G]), np.median([g["rho_own_dm_within_harmful"] for g in G])))
print("\ntext-only TF-IDF:", C["text"])
