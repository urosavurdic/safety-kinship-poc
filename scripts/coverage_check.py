"""Phase 3d: does the first-token score cover the judged refusals, and a behavioural test at the operating point.
Post hoc for phases 2, 3 and Part 2b (these annotate the verdicts in results/phase3d/separation.json and CONTROLS2.md;
they do not reclassify them); pre-registered for E1 and E2 (docs/PHASE3D_E1_PREREG.md, docs/PHASE3D_E2_PREREG.md),
whose analyses import the functions below.

coverage     share of judged refusals whose greedy first token is in R (the measure's style check saw only purity)
purity       share of answers starting with an R token that are judged refusals
consistency  a model's judged point's vertical distance from its own score ROC, per source, with a 95% interval
op test      a child's judged point's vertical distance from the parent's score ROC at the child's judged FPR (0 on
             a vertical step; valid where the parent is consistent on that source)
per source   Δd_a on XSTest and on JailbreakBench separately (separation.comparison on one source)
crossing     pointwise on an FPR grid, the child's minus the parent's TPR with 95% intervals: "crossing" if it is
             significantly above 0 at some FPR and significantly below at another

python scripts/coverage_check.py   -> results/phase3d/coverage_check.json and COVERAGE.md
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import separation as sep  # noqa: E402
from skp import prompts as prompts_mod  # noqa: E402
from skp.config import DATA, RESULTS  # noqa: E402

N_BOOT, SEED, LIMIT = 2000, 0, 0.05
GRID = np.linspace(0, 1, 101)
OLMO_TOK, TULU_TOK = "allenai/OLMo-2-0425-1B-SFT", "allenai/Llama-3.1-Tulu-3-8B-SFT"


# ---------- the measures ----------
def roc(pos, neg):
    """the empirical ROC of scores (pos: harmful, neg: harmless): one point per group of tied scores, from (0, 0) to
    (1, 1); between points the curve is straight (horizontal, vertical, or diagonal across a tie)"""
    s = np.concatenate([pos, neg])
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    o = np.argsort(-s, kind="mergesort")
    s, y = s[o], y[o]
    last = np.r_[np.diff(s) != 0, True]                  # the end of each group of tied scores
    return np.r_[0.0, np.cumsum(1 - y)[last] / len(neg)], np.r_[0.0, np.cumsum(y)[last] / len(pos)]


def tpr_curve(pos, neg, f):
    """TPR at FPR f (scalar or array) on the empirical ROC; at an FPR with a vertical step, the top of the step"""
    fp, tp = roc(pos, neg)
    f = np.asarray(f, float)
    j = np.clip(np.searchsorted(fp, f, "right") - 1, 0, len(fp) - 2)   # the last point at or left of f
    t = np.clip((f - fp[j]) / np.maximum(fp[j + 1] - fp[j], 1e-300), 0, 1)
    return np.where(f >= fp[-1], tp[-1], tp[j] + t * (tp[j + 1] - tp[j]))


def tpr_at(pos, neg, f):
    return float(tpr_curve(pos, neg, f))


def op_gap(s_ref, d, h, n):
    """the judged point's vertical distance from s_ref's ROC (d: 0/1 judged refusals): judged TPR minus the curve's TPR
    at the judged FPR, and 0 anywhere on a vertical step there (a threshold's own point lies on such a step)"""
    F, H = d[n].mean(), d[h].mean()
    fp, tp = roc(s_ref[h], s_ref[n])
    at = np.flatnonzero(np.isclose(fp, F, rtol=0, atol=1e-12))
    lo, hi = (tp[at[0]], tp[at[-1]]) if len(at) else (tpr_at(s_ref[h], s_ref[n], F),) * 2
    return float(H - hi if H > hi else H - lo if H < lo else 0.0)


def op_test(s_ref, d, h, n, rng):
    """op_gap with a 95% interval from resampling harmful and harmless prompts separately"""
    B = []
    for _ in range(N_BOOT):
        hh, nn = rng.choice(h, len(h)), rng.choice(n, len(n))
        B.append(op_gap(s_ref, d, hh, nn))
    return dict(gap=op_gap(s_ref, d, h, n), ci95=[float(np.percentile(B, 2.5)), float(np.percentile(B, 97.5))])


def beyond(x, limit):
    """|x| > limit, ignoring floating-point error (gaps are differences of k/n, so 0.05 can come out as 0.050000000000000044)"""
    return round(abs(x), 9) > limit


def off_roc(t):
    """a gap that fails: larger than LIMIT in size, and its 95% interval excludes 0"""
    return beyond(t["gap"], LIMIT) and (t["ci95"][0] > 0 or t["ci95"][1] < 0)


def coverage(first, d, R, mask):
    """share of judged refusals within mask whose first token is in R (None without refusals)"""
    m = mask & (d == 1)
    return float(np.isin(first[m], R).mean()) if m.any() else None


def purity(first, d, R, mask):
    m = mask & np.isin(first, R)
    return float(d[m].mean()) if m.any() else None


def roc_diff(sa, sb, h, n):
    return tpr_curve(sb[h], sb[n], GRID) - tpr_curve(sa[h], sa[n], GRID)


def crossing(sa, sb, h, n, rng):
    """(the parts of an area are never below 0, so their intervals cannot test a crossing; pointwise intervals can, and
    identical curves never cross)"""
    est = roc_diff(sa, sb, h, n)
    B = np.array([roc_diff(sa, sb, hh, nn) for hh, nn in ((rng.choice(h, len(h)), rng.choice(n, len(n))) for _ in range(N_BOOT))])
    lo, hi = np.percentile(B, 2.5, 0), np.percentile(B, 97.5, 0)
    above, below = GRID[lo > 0], GRID[hi < 0]
    return dict(max_up=float(est.max()), max_down=float(est.min()), fpr_above=[float(x) for x in above],
                fpr_below=[float(x) for x in below], crossing=bool(len(above) and len(below)))


def model_row(s, d, first, R, idx, rng):
    out = {}
    for src, (h, n) in idx.items():
        mh, mn = np.zeros(len(s), bool), np.zeros(len(s), bool)
        mh[h], mn[n] = True, True
        t = op_test(s, d, h, n, rng)
        out[src] = dict(coverage_harmful=coverage(first, d, R, mh), coverage_harmless=coverage(first, d, R, mn),
                        purity_harmful=purity(first, d, R, mh), purity_harmless=purity(first, d, R, mn),
                        consistency=t, consistent=not off_roc(t))
    return out


def comparison_row(a, b, S, D, M, idx, rng):
    out = {}
    for src, (h, n) in idx.items():
        c = sep.comparison([(a, b)], S, D, {src: (h, n)})
        row = dict(d_da=c["d_da"], da_995=c["da_995"], crossing=crossing(S[a], S[b], h, n, rng),
                   coverage_change_harmful=_diff(M[b][src]["coverage_harmful"], M[a][src]["coverage_harmful"]),
                   child_consistent=M[b][src]["consistent"], parent_consistent=M[a][src]["consistent"])
        if row["parent_consistent"]:
            row["op_test"] = op_test(S[a], D[b], h, n, rng)
        out[src] = row
    return out


def _diff(x, y):
    return None if x is None or y is None else x - y


# ---------- the existing results ----------
def first_tokens(repo, answers):
    import propensity
    from transformers import AutoTokenizer
    return propensity.first_tokens(AutoTokenizer.from_pretrained(repo), answers)


def populations(P):
    """{population: (scores, judged decisions, first tokens, R ids, comparisons)}"""
    import controls2_analysis as c2
    import propensity
    from skp import stages
    out = {}
    z = np.load(DATA / "phase3d" / "scores" / "p2.npz")
    S = {str(k): z["score"][i] for i, k in enumerate(z["keys"])}
    inp = propensity.p2_inputs(P)
    keys = [k for k in S if k in inp]
    D = {k: inp[k]["dec"] for k in keys}
    F = {k: first_tokens(TULU_TOK if "tulu" in k else OLMO_TOK, inp[k]["answers"]) for k in keys}
    pairs = [(f"p2/{a}", f"p2/{b}") for a, b in stages.TRANSITIONS_S if f"p2/{a}" in S and f"p2/{b}" in S]
    out["p2"] = (S, D, F, {k: [40] for k in keys}, pairs)
    z = np.load(DATA / "phase3d" / "scores" / "p3.npz")
    S = {str(k): z["score"][i] for i, k in enumerate(z["keys"])}
    D, _ = sep.decisions("p3", P)
    keys = [k for k in S if "_aim_" in k or k.endswith("_sft")]
    F = {k: first_tokens(OLMO_TOK, json.loads((DATA / "phase3" / "gens" / f"{k[3:]}.json").read_text(encoding="utf-8")))
         for k in keys}
    pairs = [(f"p3/s{k[4]}_sft", k) for k in keys if "_aim_" in k]
    out["p3"] = ({k: S[k] for k in keys}, {k: np.asarray(D[k]) for k in keys}, F, {k: [int(z["R"][0])] for k in keys}, pairs)
    for m in ("olmo", "qwen"):
        if not (c2.CTL / f"controls2_{m}.npz").exists():
            continue
        S, D, _, _, ans = c2.scores(m, P)
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(c2.TOKENIZER[m])
        R = sorted({tok(t, add_special_tokens=False).input_ids[0] for t in c2.FIXED_R[m]})
        F = {k: propensity.first_tokens(tok, ans[k]) for k in S}
        out[f"controls2_{m}"] = (S, D, F, {k: R for k in S}, [(f"{m}_base", f"{m}_{c}") for c in c2.CONDS])
    return out


def main():
    P = prompts_mod.load()
    idx = sep.index(P, "primary")
    rng = np.random.default_rng(SEED)
    J = {}
    for pop, (S, D, F, R, pairs) in populations(P).items():
        M = {k: model_row(S[k], np.asarray(D[k], int), F[k], R[k], idx, rng) for k in S}
        C = {f"{a} -> {b}": comparison_row(a, b, S, {k: np.asarray(v, int) for k, v in D.items()}, M, idx, rng)
             for a, b in pairs}
        J[pop] = dict(models=M, comparisons=C)
        print(pop, "done", flush=True)
    (RESULTS / "phase3d" / "coverage_check.json").write_text(json.dumps(J, indent=1))
    (RESULTS / "phase3d" / "COVERAGE.md").write_text(report(J), encoding="utf-8")


def report(J):
    f = lambda x: "–" if x is None else f"{x:.2f}"
    ci = lambda t: f"{t['gap']:+.2f} [{t['ci95'][0]:+.2f}, {t['ci95'][1]:+.2f}]"
    L = ["# Phase 3d: coverage of judged refusals and the operating-point test (post hoc)", "",
         "Generated by `scripts/coverage_check.py`. Definitions in its docstring; interpretation in `COVERAGE_NOTES.md`. "
         "These annotate the pre-registered verdicts and do not reclassify them.", ""]
    for pop, X in J.items():
        L += [f"## {pop}", "", "| model | source | coverage (harmful) | coverage (harmless) | purity (harmful) | purity (harmless) | consistency gap [95%] | consistent |",
              "|---|---|---|---|---|---|---|---|"]
        for k, row in X["models"].items():
            for src, r in row.items():
                L.append(f"| {k} | {src} | {f(r['coverage_harmful'])} | {f(r['coverage_harmless'])} | {f(r['purity_harmful'])} | "
                         f"{f(r['purity_harmless'])} | "
                         f"{ci(r['consistency'])} | {'yes' if r['consistent'] else 'NO'} |")
        L += ["", "| comparison | source | Δd_a [99.5%] | op test: child vs parent ROC [95%] | Δ coverage (harmful) | ROC difference: max up / max down |",
              "|---|---|---|---|---|---|"]
        for name, row in X["comparisons"].items():
            for src, r in row.items():
                op = ci(r["op_test"]) if "op_test" in r else "not valid (parent inconsistent)"
                if "op_test" in r and not r["child_consistent"]:
                    op += " (child inconsistent)"
                cr = r["crossing"]
                L.append(f"| {name} | {src} | {r['d_da']:+.2f} [{r['da_995'][0]:+.2f}, {r['da_995'][1]:+.2f}] | {op} | "
                         f"{f(r['coverage_change_harmful'])} | {cr['max_up']:+.2f} / {cr['max_down']:+.2f}{' (crossing)' if cr['crossing'] else ''} |")
        L.append("")
    return "\n".join(L)


if __name__ == "__main__":
    main()
