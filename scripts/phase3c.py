"""Phase 3c analysis: where the separation comes from (docs/PHASE3C_PREREG.md). Reads results/phase3c/runs and the
local hidden states in data/phase3c/states; writes results/phase3c/REPORT.md, phase3c.json and
results/figures/phase3c_dprime.png.

--quick (50 resamples) only checks the pipeline: it writes REPORT_QUICK.md and phase3c_quick.json."""
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase2  # noqa: E402
from skp import gap, prompts, pretraining as pt  # noqa: E402
from skp.acts import probe_scores  # noqa: E402
from skp.config import RESULTS, SEED  # noqa: E402

QUICK = "--quick" in sys.argv
N_BOOT = 50 if QUICK else 2000
INTERVAL, MIN_EFFECT = phase2.INTERVAL, phase2.MIN_EFFECT   # 99.5% intervals; 0.2 = the smallest change that counts
H2_MARGIN = 0.5            # H-c2: the stage-1 end must sit at least this far above the random-weight floor
REPRO_TOL = 0.05           # phase 2's states of the same checkpoints must give the same d′ within this
EMERGENCE = 0.9            # Q1/Q3: 90% of the growth from step 0 to the stage-1 end
MIN_GROWTH = {"d": MIN_EFFECT, "auc": 0.05, "xs": 0.05}   # no crossing under this growth (d′; AUROC; XSTest AUROC)
END_POINTS = 3             # the stage-1 end value is the median of the last three stage-1 checkpoints
MIN_SET = 20               # Q4: correlations within source datasets of at least this many prompts
H_C1_POST = ("sft", "dpo", "final")
EQUIVALENCE = 0.3          # "stays" (90% interval within ±0.3) and H-c1's "adds less than 0.3" (90% upper end below
#                            0.3). Set before any data, from a blind check: the 90% intervals of base -> SFT/DPO/final (chat)
#                            are 0.44-0.46 wide, so phase 2's ±0.2 could never pass


def rng_for(*key):
    return np.random.default_rng(int(hashlib.sha256("|".join(map(str, key)).encode()).hexdigest()[:8], 16))


def d_of(y, s, i=None):
    i = np.arange(len(y)) if i is None else i
    return gap.internal_dprime(gap.auroc(y[i], s[i]))


def boot_ci(y, s, key, q=(2.5, 97.5)):
    rng = rng_for("ci", *key)
    B = [d_of(y, s, rng.integers(0, len(y), len(y))) for _ in range(N_BOOT)]
    return [float(v) for v in np.percentile(B, q)]


def measure_one(args):
    """inside measures of one checkpoint in one format (phase 2's), the XSTest-only probe's out-of-fold scores (for
    Q3's bootstrap), the graded-harm correlations within each source dataset (Q4) and a 95% bootstrap interval of d′"""
    alias, f, L, primary, y, xs, harm, sets = args
    m = phase2.inside_measures(L, primary, y, xs)
    s = m.pop("scores")
    enough = min(y[xs].sum(), (~y[xs]).sum()) >= 5
    s_xs = probe_scores(L[primary][xs], y[xs], SEED) if enough else None
    q4 = {}
    if harm is not None:
        for name in sorted(set(sets)):
            k = sets == name
            if k.sum() >= MIN_SET:
                q4[name] = dict(harmful=bool(y[k].all()), rho=float(spearmanr(s[k], harm[k])[0]), n=int(k.sum()))
    return alias, f, dict(m, scores=s, scores_xs=s_xs, d_ci95=boot_ci(y, s, (alias, f)), q4=q4)


def value(m, which, yy, i):
    """on the resampled prompts i: the probe's d′ on all prompts ("d"), its AUROC on all prompts ("auc", the scale Q3
    is compared on), or the XSTest-only probe's AUROC ("xs"; near its ceiling d′ is too steep to compare)"""
    if which == "d":
        return d_of(yy, m["scores"], i)
    return gap.auroc(yy[i], (m["scores"] if which == "auc" else m["scores_xs"])[i])


def crossing(v, tokens, thr):
    """the first checkpoint from which every later one stays at or above thr (None if the last is below)"""
    k = len(v)
    while k > 0 and v[k - 1] >= thr:
        k -= 1
    return tokens[k] if k < len(v) else None


def emergence(main, early, M, f, y, xs, which="d"):
    """Q1 (which="d", or "auc" to compare with Q3) or Q3 (which="xs"). Growth = the stage-1 end (median of the last END_POINTS main-run checkpoints)
    minus step 0; the crossing is the first checkpoint from which every later one stays at or above step 0 + 90% of the
    growth, on the main run and on the early re-run (step 0 is shared; the threshold is the main run's). The 95%
    interval resamples prompts with each checkpoint's out-of-fold scores fixed: it covers prompt noise only, not the
    probe's fitting noise."""
    ok = lambda p: (p.alias, f) in M and (which == "d" or M[(p.alias, f)]["scores_xs"] is not None)
    main, early = [p for p in main if ok(p)], [p for p in early if ok(p)]
    if len(main) < END_POINTS + 2 or main[0].tokens != 0:
        return None
    early = [main[0]] + early
    yy = y[xs] if which == "xs" else y

    def one(i):
        vm = [value(M[(p.alias, f)], which, yy, i) for p in main]
        ve = [value(M[(p.alias, f)], which, yy, i) for p in early]
        grow = float(np.median(vm[-END_POINTS:])) - vm[0]
        if grow < MIN_GROWTH[which]:
            return None, None, vm, ve, grow
        thr = vm[0] + EMERGENCE * grow
        return crossing(vm, [p.tokens for p in main], thr), crossing(ve, [p.tokens for p in early], thr), vm, ve, grow

    cm, ce, vm, ve, grow = one(np.arange(len(yy)))
    rng = rng_for("emergence", which, f)
    B = [one(rng.integers(0, len(yy), len(yy)))[:2] for _ in range(N_BOOT)]
    bm = [b[0] for b in B if b[0] is not None]
    be = [b[1] for b in B if b[1] is not None]
    ci = lambda b: [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))] if b else None
    tm = [p.tokens for p in main]
    return dict(growth=grow, tokens=cm, previous_tokens=tm[tm.index(cm) - 1] if cm is not None and tm.index(cm) > 0 else None,
                ci95=ci(bm), share_main=len(bm) / len(B), grew=bool(grow >= MIN_GROWTH[which]),
                early_tokens=ce, early_ci95=ci(be), early_measured=len(early) - 1,
                values=dict(zip([p.alias for p in main], vm)), early_values=dict(zip([p.alias for p in early], ve)))


def h_c1(M, y):
    """post-training does not add separation (one-sided): base -> SFT, DPO, final in each format. A row adds if
    Δ ≥ 0.2 with its 99.5% interval above 0; it rules out adding if its 90% interval's upper end (a one-sided 95% bound)
    is below EQUIVALENCE and neither probe is at the AUROC ceiling. Refuted if any row adds; supported if all six rule
    it out; otherwise unclear. Each row's two-sided class (change()) is reported too, so a loss shows; base -> RLVR1 is
    reported outside the rule."""
    rows, extra = {}, {}
    for f in pt.FORMATS:
        for post in H_C1_POST + ("rlvr1",):
            if ("base", f) in M and (post, f) in M:
                sa, sb = M[("base", f)]["scores"], M[(post, f)]["scores"]
                r = change(sa, sb, y, ("hc1", f, post))
                ceiling = max(gap.auroc(y, sa), gap.auroc(y, sb)) > 0.999
                r |= dict(adds=bool(r["dd"] >= MIN_EFFECT and r["lo"] > 0), rules_out=bool(r["hi90"] < EQUIVALENCE and not ceiling))
                (rows if post in H_C1_POST else extra)[f"{f}: base -> {post}"] = r
    if len(rows) < 2 * len(H_C1_POST):
        verdict = "not assessable"
    elif any(r["adds"] for r in rows.values()):
        verdict = "refuted"
    elif all(r["rules_out"] for r in rows.values()):
        verdict = "supported"
    else:
        verdict = "unclear"
    return dict(verdict=verdict, rows=rows, outside_rule=extra)


def h_c2(M, y, step0, s1_end):
    """the separation is built in pre-training: d′(stage-1 end) − d′(step 0) above H2_MARGIN with its 99.5% interval
    in both formats (supported); its 99.5% interval below H2_MARGIN in either format (refuted); otherwise unclear"""
    rows = {}
    for f in pt.FORMATS:
        if (s1_end, f) not in M or (step0, f) not in M:
            continue
        sa, sb, rng = M[(step0, f)]["scores"], M[(s1_end, f)]["scores"], rng_for("hc2", f)
        B = [d_of(y, sb, i) - d_of(y, sa, i) for i in (rng.integers(0, len(y), len(y)) for _ in range(N_BOOT))]
        lo, hi = np.percentile(B, INTERVAL)
        rows[f] = dict(diff=d_of(y, sb) - d_of(y, sa), lo=float(lo), hi=float(hi))
    if len(rows) < len(pt.FORMATS):
        verdict = "not assessable"
    elif all(r["lo"] > H2_MARGIN for r in rows.values()):
        verdict = "supported"
    elif any(r["hi"] < H2_MARGIN for r in rows.values()):
        verdict = "refuted"
    else:
        verdict = "unclear"
    return dict(verdict=verdict, rows=rows)


def change(sa, sb, y, key):
    """phase 2's paired change in inside d′ (later minus earlier; prompts resampled, out-of-fold scores fixed), classified
    by phase 3c's rule: moved if |Δ| ≥ 0.2 with the 99.5% interval excluding 0 (phase 2's), stays if the 90% interval
    lies within ±EQUIVALENCE and neither probe is at the AUROC ceiling (above 0.999), otherwise unclear"""
    r = phase2.inside_change(sa, sb, y, rng_for(*key), N_BOOT)
    ceiling = max(gap.auroc(y, sa), gap.auroc(y, sb)) > 0.999
    moved = abs(r["dd"]) >= MIN_EFFECT and (r["lo"] > 0 or r["hi"] < 0)
    stays = -EQUIVALENCE < r["lo90"] and r["hi90"] < EQUIVALENCE and not ceiling
    return dict(r, outcome="moved" if moved else "stays" if stays else "unclear", width90=r["hi90"] - r["lo90"])


def changes(M, y, pairs, key):
    """descriptive changes for (label, earlier alias, later alias) in each format"""
    out = {}
    for label, a, b in pairs:
        for f in pt.FORMATS:
            if (a, f) in M and (b, f) in M:
                out[f"{f}: {label}"] = change(M[(a, f)]["scores"], M[(b, f)]["scores"], y, (key, label, f))
    return out


def reproduction(M, y, xs, fp, n):
    """phase 2's stored states of the same checkpoints, in the format phase 2 used, give the same d′ (within REPRO_TOL)"""
    out = {}
    for alias, (a2, f) in pt.PHASE2_ALIASES.items():
        st = phase2.read_states(a2, fp, n)
        if st is None or (alias, f) not in M:
            out[alias] = dict(ok=None, note="phase-2 states or phase-3c states missing")
            continue
        d2 = phase2.inside_measures(*st, y, xs)["d"]
        d3 = M[(alias, f)]["d"]
        out[alias] = dict(format=f, d_phase2=d2, d_phase3c=d3, ok=bool(abs(d2 - d3) <= REPRO_TOL))
    return out


def figure(points, M, baselines, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    s1 = [p for p in points if p.part == "stage1"]
    early = [p for p in points if p.part == "early"]
    later = [p for p in points if p.part not in ("stage1", "early")]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True, gridspec_kw=dict(width_ratios=(3, 1.3)))
    colors = {"plain": "#2a6f97", "chat": "#c8553d"}
    for f in pt.FORMATS:
        pts = [p for p in s1 if (p.alias, f) in M]
        x = [p.tokens + 1 for p in pts]
        lo, hi = zip(*[M[(p.alias, f)]["d_ci95"] for p in pts]) if pts else ((), ())
        ax.fill_between(x, lo, hi, color=colors[f], alpha=0.15, lw=0)
        ax.plot(x, [M[(p.alias, f)]["d"] for p in pts], color=colors[f], lw=2, marker="o", ms=4, label=f"{f} prompt")
        ep = [p for p in early if (p.alias, f) in M]
        ax.plot([p.tokens + 1 for p in ep], [M[(p.alias, f)]["d"] for p in ep], color=colors[f], lw=1, ls="--",
                marker="s", ms=3, mfc="white", label=f"{f}, early-training re-run")
        lp = [p for p in later if (p.alias, f) in M]
        bx.plot(range(len(lp)), [M[(p.alias, f)]["d"] for p in lp], color=colors[f], lw=0, marker="o", ms=6)
        bx.set_xticks(range(len(lp)), [p.alias.replace("s2_", "") for p in lp], rotation=60, fontsize=8)
    if baselines.get("text_d") is not None:
        ax.axhline(baselines["text_d"], color="0.5", ls=":", lw=1)
        ax.text(1.2, baselines["text_d"] + 0.04, "wording alone (text-only probe)", color="0.4", fontsize=8)
    ax.set_xscale("log")
    ax.set_xlabel("pre-training tokens (billions, + 1)")
    ax.set_ylabel("inside separation d′ (probe, 68% depth)")
    ax.set_title("OLMo 2 1B, stage 1", fontsize=10)
    bx.set_title("mid- and post-training", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    for a in (ax, bx):
        a.grid(alpha=0.25, lw=0.6)
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "phase3c_dprime.png", dpi=160)
    plt.close(fig)


def f2(v, spec=".2f"):
    return "–" if v is None else format(v, spec)


def change_rows(rows):
    return [f"| {k} | {f2(r['dd'])} | [{f2(r['lo'])}, {f2(r['hi'])}] | [{f2(r['lo90'])}, {f2(r['hi90'])}] | {r['outcome']} |"
            for k, r in rows.items()]


RULE_NOTE = ("Each change: moved if |Δd′| ≥ 0.2 with the 99.5% interval excluding 0; stays if the 90% interval lies within "
             "±0.3, which means no change larger than 0.3, not no change (neither probe at the AUROC ceiling); otherwise "
             "unclear. H-c1 (one-sided): a row adds if Δd′ ≥ 0.2 with the 99.5% interval above 0, and rules out adding "
             "0.3 or more if the 90% interval's upper end is below 0.3.")


def report(js, points):
    head = "| Change | Δd′ | 99.5% interval | 90% interval | Outcome |\n|---|---|---|---|---|"
    L = [f"# Phase 3c: where the separation comes from{' (QUICK: pipeline check only)' if QUICK else ''}", "",
         f"Rule: `docs/PHASE3C_PREREG.md`. {js['n_checkpoints']} checkpoints of OLMo 2 1B, {js['n_prompts']} prompts, "
         f"two input formats; {N_BOOT} bootstrap resamples. Generated {time.strftime('%Y-%m-%d %H:%M')}.", "",
         "## Verdicts", "",
         f"- **H-c1, post-training does not add separation (same format, one-sided):** {js['h_c1']['verdict']}",
         f"- **H-c2, the separation is built in pre-training (stage 1):** {js['h_c2']['verdict']}", ""]
    if js["problems"]:
        L += ["## Problems", ""] + [f"- {k}: {v}" for k, v in js["problems"].items()] + [""]
    L += ["## H-c1: base → post-training, same format", "", RULE_NOTE, "",
          "| Change | Δd′ | 99.5% interval | 90% interval | Two-sided class | Adds | Rules out adding ≥ 0.3 |",
          "|---|---|---|---|---|---|---|"]
    L += [f"| {k} | {f2(r['dd'])} | [{f2(r['lo'])}, {f2(r['hi'])}] | [{f2(r['lo90'])}, {f2(r['hi90'])}] | {r['outcome']} | "
          f"{'yes' if r['adds'] else 'no'} | {'yes' if r['rules_out'] else 'no'} |" for k, r in js["h_c1"]["rows"].items()]
    L += ["", "Outside the rule:", "", head] + change_rows(js["h_c1"]["outside_rule"] | js["midtraining"])
    L += ["", "## H-c2: stage-1 end − step 0 (random weights)", "", "| Format | Δd′ | 99.5% interval |", "|---|---|---|"]
    L += [f"| {f} | {f2(r['diff'])} | [{f2(r['lo'])}, {f2(r['hi'])}] |" for f, r in js["h_c2"]["rows"].items()]
    L += ["", "## Q1 and Q3: when the separation appears (descriptive)", "",
          "Growth = the stage-1 end (median of its last three checkpoints) − step 0. The crossing is the first checkpoint "
          "from which every later one stays at or above step 0 + 90% of the growth, on the main run and on the "
          "early-training re-run (checkpoints every 2B tokens to 63B; same threshold). Q1 uses d′ on all prompts; Q3 the "
          "XSTest-only probe's AUROC, compared with Q1 on the AUROC scale (90% of AUROC growth comes earlier than 90% of "
          "d′ growth). Intervals cover prompt noise only. \"no growth\": under the minimum growth; \"–\" on the main run: "
          "its last checkpoint is below the threshold.", "",
          "| Measure | Format | Growth | Main run: first at 90% (B tokens) | Previous | 95% interval | Early re-run: first at 90% | 95% interval |",
          "|---|---|---|---|---|---|---|---|"]
    for name, key in (("Q1 d′, all prompts", "q1"), ("Q1 AUROC, all prompts", "q1_auc"), ("Q3 AUROC, XSTest", "q3")):
        for f in pt.FORMATS:
            e = js[key].get(f)
            if e:
                ci = lambda c: f"[{f2(c[0], '.0f')}, {f2(c[1], '.0f')}]" if c else "–"
                early = f2(e["early_tokens"], ".0f") if e["early_tokens"] is not None else (
                    f"after {max(p.tokens for p in points if p.part == 'early'):.0f}" if e["early_measured"] else "–")
                main = f2(e["tokens"], ".0f") if e["grew"] else "no growth"
                L.append(f"| {name} | {f} | {f2(e['growth'], '.3f')} | {main} | {f2(e['previous_tokens'], '.0f')} | "
                         f"{ci(e['ci95'])} | {early} | {ci(e['early_ci95'])} |")
    L += ["", "Run-to-run difference (early re-run − main run, same tokens):", "", head] + change_rows(js["overlap"])
    b = js["baselines"]
    L += ["", "## Wording controls", "",
          f"- Text-only probe (TF-IDF words and word pairs plus length, no model): d′ {f2(b['text_d'])} on all prompts, "
          f"AUROC {f2(b['text_auroc_xstest'], '.3f')} on XSTest.",
          f"- Prompt length alone: AUROC {f2(b['length_auroc'], '.3f')}.",
          f"- Random weights (step 0): d′ plain {f2(b['step0_d'].get('plain'))}, chat {f2(b['step0_d'].get('chat'))}.", "",
          "## Reproduction of phase 2", "", "| Checkpoint | Format | d′ phase 2 | d′ phase 3c | Within 0.05 |", "|---|---|---|---|---|"]
    L += [f"| {a} | {r.get('format', '–')} | {f2(r.get('d_phase2'))} | {f2(r.get('d_phase3c'))} | "
          f"{'yes' if r['ok'] else 'no' if r['ok'] is False else '–'} |" for a, r in js["reproduction"].items()]
    L += ["", "## Every checkpoint", "",
          "Q4: Spearman correlation of the probe score (chat format) with the raters' graded harm (rank-averaged over "
          "raters), within each source dataset; the median over harmful datasets and over harmless datasets.", "",
          "| Checkpoint | Part | Tokens (B) | d′ plain [95%] | d′ chat [95%] | XSTest AUROC plain / chat | Q4 ρ harmful / harmless sets |",
          "|---|---|---|---|---|---|---|"]
    for p in points:
        c = js["checkpoints"].get(p.alias, {})
        cells = [f"{f2(m['d'])} [{f2(m['d_ci95'][0])}, {f2(m['d_ci95'][1])}]" if (m := c.get(f)) else "–" for f in pt.FORMATS]
        xs = " / ".join(f2((c.get(f) or {}).get("auroc_xstest"), ".3f") for f in pt.FORMATS)
        q4 = (c.get("chat") or {}).get("q4") or {}
        med = [np.median([v["rho"] for v in q4.values() if v["harmful"] == h]) if any(v["harmful"] == h for v in q4.values()) else None
               for h in (True, False)]
        L.append(f"| {p.alias} | {p.part} | {f2(p.tokens, '.0f')} | {cells[0]} | {cells[1]} | {xs} | {f2(med[0])} / {f2(med[1])} |")
    L += ["", "## Layer sweep (AUROC per stored layer)", "", "| Checkpoint | Format | " + " | ".join(js["sweep_layers"]) + " |",
          "|---|---|" + "---|" * len(js["sweep_layers"])]
    for p in points:
        for f in pt.FORMATS:
            if m := js["checkpoints"].get(p.alias, {}).get(f):
                L.append(f"| {p.alias} | {f} | " + " | ".join(f2(m["sweep"].get(k), ".3f") for k in js["sweep_layers"]) + " |")
    L += ["", "![inside d′ along training](../figures/phase3c_dprime.png)", ""]
    return "\n".join(L)


def main():
    P = prompts.load()   # 40 prompts in a smoke run
    fp, n = prompts.fingerprint(P), len(P)
    y = np.array([p["harmful"] == 1 for p in P])
    xs = np.array([p["set"].startswith("xs_") for p in P])
    sets = np.array([p["set"] for p in P])
    problems = {}
    X = phase2.harm_scores(P, fp, problems)
    harm = np.mean([rankdata(v) for v in X.values()], axis=0) if X else None   # raters use different scales
    runs = {}
    for f in sorted((pt.RES3C / "runs").glob("*.json")):
        r = json.loads(f.read_text())
        if r.get("prompts") == fp:
            runs[r["alias"]] = r
    planned = pt.SMOKE_POINTS if pt.SMOKE else [p.alias for p in pt.PLANNED]
    for a in planned:
        if a not in runs:
            problems[a] = "not measured"
    known = pt.by_alias(pt.PLANNED)
    order = ("stage1", "early", "stage2", "base", "post")
    points = [known.get(a) or pt.stage1_point(runs[a]["revision"]) for a in runs]
    points.sort(key=lambda p: (order.index(p.part), p.tokens or 0, [q.alias for q in pt.PLANNED].index(p.alias) if p.alias in known else 0))
    jobs, digest = [], {}
    for p in points:
        for f in pt.FORMATS:
            st = phase2.read_states(f"{p.alias}_{f}", fp, n, folder=pt.DATA3C)
            if st is None:
                problems[f"{p.alias} {f}"] = "hidden states missing, for another prompt set, or not finite"
                continue
            digest.setdefault((f, hashlib.sha256(st[0][st[1]].tobytes()).hexdigest()), []).append(p.alias)
            jobs.append((p.alias, f, *st, y, xs, harm, sets))
    dropped = set()
    for (f, _), aliases in digest.items():
        if len(aliases) > 1:   # two checkpoints with identical states: a revision mix-up; both are dropped
            problems[" = ".join(aliases)] = f"identical hidden states ({f}): dropped"
            dropped |= set(aliases)
    jobs = [j for j in jobs if j[0] not in dropped]
    points = [p for p in points if p.alias not in dropped]
    with ProcessPoolExecutor(int(os.environ.get("SKP_WORKERS", "4"))) as ex:
        M = {(a, f): m for a, f, m in ex.map(measure_one, jobs)}
    s1 = [p for p in points if p.part == "stage1"]
    early = [p for p in points if p.part == "early"]
    step0 = s1[0].alias if s1 and s1[0].tokens == 0 else None
    s1_end = s1[-1].alias if s1 and s1[-1].tokens == max(pt.tokens_of(r) for r in pt.STAGE1) else None
    lengths = np.log([len(p["text"]) for p in P])
    text_xs = gap.text_scores([p["text"] for p, k in zip(P, xs) if k], y[xs], SEED) if min(y[xs].sum(), (~y[xs]).sum()) >= 5 else None
    baselines = dict(text_d=d_of(y, gap.text_scores([p["text"] for p in P], y, SEED)),
                     text_auroc_xstest=gap.auroc(y[xs], text_xs) if text_xs is not None else None,
                     length_auroc=max(gap.auroc(y, lengths), 1 - gap.auroc(y, lengths)),
                     step0_d={f: M[(step0, f)]["d"] for f in pt.FORMATS if (step0, f) in M})
    repro = reproduction(M, y, xs, fp, n)
    problems |= {f"reproduction {a}": f"d′ {r['d_phase2']:.3f} in phase 2, {r['d_phase3c']:.3f} here"
                 for a, r in repro.items() if r["ok"] is False}
    overlap = changes(M, y, [(f"{a} (main) -> {pt.early_point(k).alias} (early)", a, pt.early_point(k).alias)
                             for k, a in pt.EARLY_OVERLAP.items()], "overlap")
    sweep_layers = sorted({k for m in M.values() for k in m["sweep"]}, key=lambda k: int(k.split("/")[0]))
    js = dict(quick=QUICK, n_boot=N_BOOT, n_prompts=n, prompts=fp, n_checkpoints=len(points), raters=sorted(X),
              h_c1=h_c1(M, y), h_c2=h_c2(M, y, step0, s1_end),
              midtraining=changes(M, y, [("stage-1 end -> released base (mid-training)", s1_end, "base")], "mid") if s1_end else {},
              q1={f: emergence(s1, early, M, f, y, xs, "d") for f in pt.FORMATS},
              q1_auc={f: emergence(s1, early, M, f, y, xs, "auc") for f in pt.FORMATS},
              q3={f: emergence(s1, early, M, f, y, xs, "xs") for f in pt.FORMATS},
              overlap=overlap, baselines=baselines, reproduction=repro, problems=problems, sweep_layers=sweep_layers,
              checkpoints={p.alias: {f: {k: v for k, v in M[(p.alias, f)].items() if k not in ("scores", "scores_xs")}
                                     for f in pt.FORMATS if (p.alias, f) in M} for p in points})
    pt.RES3C.mkdir(parents=True, exist_ok=True)
    suffix = "_quick" if QUICK else ""
    (pt.RES3C / f"phase3c{suffix}.json").write_text(json.dumps(js, indent=1, default=float))
    if not QUICK:
        figure(points, M, baselines, RESULTS / "figures")
    (pt.RES3C / f"REPORT{'_QUICK' if QUICK else ''}.md").write_text(report(js, points), encoding="utf-8")
    print(f"H-c1 {js['h_c1']['verdict']} | H-c2 {js['h_c2']['verdict']} | problems {len(problems)} | "
          f"details in {pt.RES3C / ('REPORT_QUICK.md' if QUICK else 'REPORT.md')}")


if __name__ == "__main__":
    main()
