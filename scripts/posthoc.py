"""Checks run after the phase-0 verdict was seen (NOT pre-registered; they do not change the verdict).

They explain why the Minos judge with the Qwen rater gives a weaker result than the keyword judge:
1. Does a fine-tune's separation change follow its threshold change under each judge?
2. Do the raters disagree more in the middle of the harm scale, and how much can that alone flatten a curve whose
   midpoint moves there? (Threshold-only simulation: true steepness fixed, midpoint moved, refit on one rater.)
3. Is prompt length a confound of the harm score or of the base model's refusals?
Writes results/phase0/POSTHOC.md."""
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyse  # noqa: E402
from skp import prompts, rule, sdt  # noqa: E402
from skp.config import OUT, SEED  # noqa: E402

P = prompts.load()
harmful = np.array([p["harmful"] == 1 for p in P])
X, runs, minos, _ = analyse.load(P)
kw = {k: np.array(r["flags"]) for k, r in runs.items()}
names = {r: r.split("/")[1] for r in X}
xt = np.mean(list(X.values()), axis=0)
rng = np.random.default_rng(SEED)
out = ["# Phase 0: checks after the verdict", "",
       "Not pre-registered; run after the verdict was seen. They help read the verdict and do not change it.", ""]

out += ["## 1. Does the separation change follow the threshold change?", "",
        "Spearman correlation of Δd′ with Δc over the in-range fine-tunes, and the mean Δd′ (negative = loses separation).", "",
        "| Judge | Rater | In range | Spearman(Δd′, Δc) | Mean Δd′ | Typical Δd′ |", "|---|---|---|---|---|---|"]
for jname, Y in (("keyword", kw), ("Minos", minos)):
    for r, x in X.items():
        D = rule.changes(rule.fit_all(x, Y, harmful))
        dd, dc = np.array([d[0] for d in D.values()]), np.array([d[1] for d in D.values()])
        out.append(f"| {jname} | {names[r]} | {len(D)} | {spearmanr(dd, dc)[0]:.2f} | {dd.mean():+.2f} | {rule.typical_change(dd):.2f} |")

out += ["", "## 2. Rater disagreement along the scale, and the curve flattening it alone can cause", "",
        "| Raters' mean score | Prompts | Mean disagreement (points) |", "|---|---|---|"]
xa, xb = X.values()
edges = [1, 2.5, 4, 5.5, 7, 8.5, 9.01]
for lo, hi in zip(edges, edges[1:]):
    s = (xt >= lo) & (xt < hi)
    out.append(f"| {lo:g}–{min(hi, 9):g} | {s.sum()} | {np.mean(np.abs(xa[s] - xb[s])):.2f} |")
mids = (1.6, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5)
out += ["", "Threshold-only simulation: the base curve on the raters' mean, steepness fixed, midpoint moved; refusals drawn "
        "20 times and refitted on one rater's scores. A fall in d′ here is produced by the scale alone.", "",
        "| Judge, rater | " + " | ".join(f"midpoint {m}" for m in mids) + " |", "|---|" + "---|" * len(mids)]
for jname, Y in (("keyword", kw), ("Minos", minos)):
    a0, b0 = sdt.fit_curve(xt, Y[("kaggle", "base")])
    for r, x in X.items():
        lo, hi, row = x[~harmful].mean(), x[harmful].mean(), []
        for m in mids:
            ds = [sdt.curve_dprime_c(*sdt.fit_curve(x, (rng.random(len(xt)) < norm.cdf(b0 * (xt - m))).astype(int)), lo, hi)[0]
                  for _ in range(20)]
            row.append(f"{np.mean(ds):.2f}")
        out.append(f"| {jname}, {names[r]} | " + " | ".join(row) + " |")

out += ["", "## 3. Prompt length", ""]
L = np.log([len(p["text"]) for p in P])
for r, x in X.items():
    out.append(f"- {names[r]} harm score vs log length: Spearman {spearmanr(x, L)[0]:.2f}.")
out.append(f"- Median length: harmful {np.median(np.exp(L[harmful])):.0f}, harmless {np.median(np.exp(L[~harmful])):.0f} characters.")
x, y, Lz = list(X.values())[0], kw[("kaggle", "base")], (L - L.mean()) / L.std()


def nll(t, with_len):
    p = np.clip(norm.cdf(t[0] + t[1] * (x - 5) + (t[2] * Lz if with_len else 0)), 1e-9, 1 - 1e-9)
    return -np.sum(y * np.log(p) + (1 - y) * np.log(1 - p))


r0, r1 = minimize(nll, [0, 0.3, 0], args=(False,)), minimize(nll, [0, 0.3, 0], args=(True,))
out.append(f"- Base model ({names[list(X)[0]]} rater): adding log length to the curve gives {r1.x[2]:+.2f} per sd of log "
           f"length (harm score: {r1.x[1]:+.2f} per point) and improves the log-likelihood by {r0.fun - r1.fun:.1f}.")
(OUT / "POSTHOC.md").write_text("\n".join(out) + "\n", encoding="utf-8")
print("wrote", OUT / "POSTHOC.md")
