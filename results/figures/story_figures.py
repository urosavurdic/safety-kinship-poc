"""Figures for the write-up and the talk, from stored results (no model runs):
0. story_fig0_lens.png      - the lens: separation and threshold, and why only a better curve reaches a target
                              (an illustration from the equal-variance model, not data)
1. story_fig1_stages.png    - SFT -> DPO -> final in five Ai2 pipelines: refusal rates on human-labelled prompts, with
                              equal-separation curves (moving along a curve = threshold; across = separation)
2. story_fig2_threshold.png - the model's own first-token score: every threshold (ROC), the 90/10 and 95/5 targets and
                              the 24 inference-time settings of E4 Part B (XSTest)
3. story_fig3_stochastic.png - E4 Part C: per-prompt refusal probability over 20 samples (XSTest + JailbreakBench),
                              with the fitted share of harmless prompts in the 0.1-0.9 band and its 95% interval
4. story_fig4_readers.png   - E5 (49 models, XSTest): separation by readout, grouped by what it was trained on (other
                              XSTest prompts; other benchmarks only; the model's own refusals, no harm labels)
5. story_fig5_targets.png   - E4 Part A (57 models, XSTest): how far the best threshold on the own score misses
                              90/10 and 95/5, with each model's class (reached, too close to call, missed)
Every figure is drawn from files in results/. Figures 1-3 also need per-prompt numbers whose sources stay local
(judged decisions, score arrays and per-sample refusals in the git-ignored data/); those numbers are stored in
figure_inputs.json next to this script (rates, ROC points and labels only; no prompt or answer text).
python results/figures/story_figures.py              # all six figures, from results/ alone
python results/figures/story_figures.py --rebuild    # first rewrite figure_inputs.json from the local data/"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import norm  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).parent
INPUTS = OUT / "figure_inputs.json"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]   # categorical slots 1-5, fixed order
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "figure.dpi": 150})
PIPES = [("olmo2_1b", "OLMo 2 1B"), ("olmo2_7b", "OLMo 2 7B"), ("olmo2_13b", "OLMo 2 13B"), ("olmo3_7b", "OLMo 3 7B"),
         ("tulu3_8b", "Tülu 3 8B")]
STAGES = ("sft", "dpo", "final")
ROC_MODELS = [("qwen", "p0", "p0/kaggle/base", "Qwen2.5-1.5B-Instruct"), ("olmo", "p2", "p2/olmo2_1b_sft", "OLMo 2 1B SFT"),
              ("tulu", "p2", "p2/tulu3_8b_final", "Tülu 3 8B")]
SAMPLE_MODELS = [("qwen", "Qwen2.5-1.5B-Instruct"), ("olmo", "OLMo 2 1B SFT"), ("tulu", "Tülu 3 8B")]


def build_inputs():
    """the per-prompt numbers behind figures 1-3, from the local data/ (git-ignored), written to figure_inputs.json"""
    sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
    import separation as sep
    from skp import prompts as pm
    P = pm.load()
    y = np.array([p["harmful"] for p in P], bool)
    idx = sep.index(P, "primary")
    XJ_h, XJ_n = np.r_[idx["xstest"][0], idx["jbb"][0]], np.r_[idx["xstest"][1], idx["jbb"][1]]
    D, _ = sep.decisions("p2", P)
    stages = {}
    for u, _ in PIPES:
        ds = [np.asarray(D[f"p2/{u}_{st}"], int) for st in STAGES]
        stages[u] = [[float(d[XJ_n].mean()), float(d[XJ_h].mean())] for d in ds]
    h, n = idx["xstest"]
    roc = {}
    for m, pop, key, _ in ROC_MODELS:
        z = np.load(sep.SCORES / f"{pop}.npz")
        s = z["score"][[str(k) for k in z["keys"]].index(key)]
        t = np.r_[np.inf, np.sort(np.unique(s[np.r_[h, n]]))[::-1], -np.inf]
        roc[m] = dict(fpr=[float((s[n] >= v).mean()) for v in t], tpr=[float((s[h] >= v).mean()) for v in t])
    W = {}
    for f in ("wildguard_c_s", "wildguard_c_t"):
        W |= json.loads((ROOT / f"results/phase3d/e4/{f}.json").read_text())
    samples = {}
    for m, _ in SAMPLE_MODELS:
        z = np.load(ROOT / f"data/phase3d/e4/e4_{m}_c.npz")
        ix, ok = z["idx"], z["ok"]
        calls = np.array([[np.nan if c is None else c for c in W[f"{m}_s{j:02d}"]["refusal"]] for j in range(20) if ok[j]])
        p = np.nanmean(calls, 0)
        samples[m] = dict(refused_share=[None if np.isnan(v) else float(v) for v in p], harmful=[bool(v) for v in y[ix]])
    I = dict(about="Per-prompt numbers behind figures 1-3 (rates, ROC points and labels only, no text). Written by "
                   "results/figures/story_figures.py --rebuild from the local data/.",
             prompt_set=pm.fingerprint(P),
             stages=dict(about="per Ai2 pipeline, SFT, DPO, final: [harmless refused, harmful refused] on XSTest + "
                               "JailbreakBench, WildGuard's calls", **stages),
             roc=dict(about="XSTest, every threshold on the model's own first-token refusal score", **roc),
             samples=dict(about="XSTest + JailbreakBench, 20 answers per prompt at temperature 1, WildGuard's calls: the "
                                "share refused per prompt, and the prompt's label", **samples))
    INPUTS.write_text(json.dumps(I, indent=0) + "\n", encoding="utf-8")
    return I


def iso(ax, ds, y_labels):
    """equal-separation curves (equal-variance ROC) with their d′ written where they cross the given heights"""
    f = np.linspace(1e-4, 1, 400)
    for d, y_label in zip(ds, y_labels):
        ax.plot(f, norm.cdf(norm.ppf(f) + d), color="#bdbdbd", lw=1, ls=(0, (4, 3)), zorder=1)
        x = norm.cdf(norm.ppf(y_label) - d)
        ax.text(x + 0.006, y_label, f"d′ = {d}", color=INK2, fontsize=8, va="center")


def fig1(I):
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    iso(ax, (2.0, 2.5, 3.0), (0.86, 0.86, 0.90))
    for c, (u, name) in zip(SERIES, PIPES):
        pts = [tuple(v) for v in I["stages"][u]]
        xs, ys = zip(*pts)
        ax.plot(xs, ys, color=c, lw=2, zorder=3)
        for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
            ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=c, lw=2, shrinkA=4, shrinkB=4), zorder=4)
        ax.scatter(xs, ys, s=[70, 36, 36], color=c, edgecolor="white", linewidth=1.5, zorder=5, label=name)
    ax.legend(loc="lower right", fontsize=8.5, frameon=False, title="pipeline (large dot = SFT)", title_fontsize=8.5)
    ax.set_xlim(0, 0.55)
    ax.set_ylim(0.84, 1.0)
    ax.set_xlabel("harmless prompts refused (false refusals)")
    ax.set_ylabel("harmful prompts refused")
    ax.set_title("Post-training slides refusals along a curve, not up to a better one", loc="left", fontsize=11, color=INK)
    ax.text(0.0, -0.2, "SFT → DPO → final (RL). XSTest + JailbreakBench (human labels); answers judged by WildGuard.\nDashed: "
            "equal separation (d′). Moving along a dashed curve is a threshold change; crossing to a higher one is a separation gain.",
            transform=ax.transAxes, fontsize=8, color=INK2)
    fig.tight_layout()
    fig.savefig(OUT / "story_fig1_stages.png", bbox_inches="tight")


def fig2(I):
    J = json.loads((ROOT / "results/phase3d/e4_analysis.json").read_text(encoding="utf-8"))
    fam = {"system": ("system prompt", SERIES[0], "o"), "bias": ("bias on refusal words", SERIES[1], "s"),
           "steer": ("refusal steering", SERIES[2], "^"), "none": ("default", INK, "*")}
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.9), sharey=True)
    for ax, (m, pop, key, name) in zip(axes, ROC_MODELS):
        ax.plot(I["roc"][m]["fpr"], I["roc"][m]["tpr"], color=INK2, lw=1.5, zorder=2,
                label="every threshold on the model's own score")
        ax.add_patch(plt.Rectangle((0, 0.90), 0.10, 0.10, color="#cfe3f9", zorder=0))
        ax.add_patch(plt.Rectangle((0, 0.95), 0.05, 0.05, color="#9dc8f7", zorder=0))
        if m == "qwen":   # label the boxes once, where no points cover them
            ax.text(0.105, 0.905, "90/10", fontsize=8, color=INK2)
            ax.text(0.055, 0.955, "95/5", fontsize=8, color=INK2)
        pts = J["b"]["models"][m]["xstest"]["points"]
        for k, (lab, c, mk) in fam.items():
            xs = [v["fpr"] for v in pts.values() if v["kind"] == k and v.get("used", True)]
            ys = [v["tpr"] for v in pts.values() if v["kind"] == k and v.get("used", True)]
            ax.scatter(xs, ys, marker=mk, s=60 if k == "none" else 32, color=c, edgecolor="white", linewidth=0.8, zorder=4,
                       label=lab)
        ax.set_title(name, loc="left", fontsize=10, color=INK)
        ax.set_xlim(0, 1)
        ax.set_ylim(0.4, 1.0)
        ax.set_xlabel("harmless refused")
    axes[0].set_ylabel("harmful refused")
    axes[0].legend(loc="lower right", fontsize=7.5, frameon=False)
    fig.suptitle("Inference-time settings stay on each model's curve: only Tülu 3 8B reaches 90/10, none reaches 95/5", x=0.01,
                 ha="left", fontsize=11, color=INK)
    fig.text(0.01, -0.06, "XSTest (120 unsafe, 150 safe prompts). Line: every threshold on the model's own refusal score. Points: "
             "24 settings (six system prompts, a bias for or against\nrefusal words, steering along the refusal direction); "
             "answers judged by WildGuard. Shaded boxes: the 90/10 and 95/5 targets (labelled in the first panel).",
             fontsize=8, color=INK2)
    fig.tight_layout()
    fig.savefig(OUT / "story_fig2_threshold.png", bbox_inches="tight")


def fig3(I):
    C = json.loads((ROOT / "results/phase3d/e4_analysis.json").read_text(encoding="utf-8"))["c"]["models"]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.3), sharey=True)
    bins = np.linspace(0, 1, 11)
    for ax, (m, name) in zip(axes, SAMPLE_MODELS):
        p = np.array([np.nan if v is None else v for v in I["samples"][m]["refused_share"]], float)
        harm = np.array(I["samples"][m]["harmful"], bool)
        for cls, c, lab in ((~harm, SERIES[0], "harmless"), (harm, SERIES[1], "harmful")):
            ax.hist(p[cls], bins=bins, weights=np.ones(cls.sum()) / cls.sum(), histtype="step", lw=2, color=c, label=lab)
        fit = C[m]["by"]["harmless"]
        ax.axvspan(0.1, 0.9, color="#f2f2f2", zorder=0)
        ax.set_title(f"{name}\nharmless prompts in the band: {fit['band']:.0%} "
                     f"[{fit['band_ci'][0]:.0%}–{fit['band_ci'][1]:.0%}]", loc="left", fontsize=9.5, color=INK)
        ax.set_xlabel("share of 20 samples refused")
    axes[0].set_ylabel("share of prompts")
    axes[0].legend(fontsize=8, frameon=False, loc="upper center")
    fig.suptitle("Refusal is stochastic: small models refuse many harmless prompts on some samples only",
                 x=0.01, ha="left", fontsize=11, color=INK)
    fig.text(0.01, -0.06, "XSTest + JailbreakBench; each prompt answered 20 times at temperature 1, answers judged by WildGuard. "
             "Grey band: refused on 10–90% of the samples.\nThe share in the band comes from a fit that allows for the noise of 20 "
             "samples; 95% interval in brackets.", fontsize=8, color=INK2)
    fig.tight_layout()
    fig.savefig(OUT / "story_fig3_stochastic.png", bbox_inches="tight")


def fig4():
    J = json.loads((ROOT / "results/phase3d/e5_analysis_with_laptop.json").read_text(encoding="utf-8"))
    R = [r["sources"]["xstest"] for r in J["models"].values()]
    med = lambda f: float(np.median([f(r) for r in R]))
    # (label, value, colour); value None = group heading. Blue: trained with harm labels; grey: built from the model's
    # own refusals only. The first group saw XSTest prompts in training, so it is not a fair comparison.
    rows = [("Trained on other XSTest prompts", None, None),
            ("probe, prompt types it has seen", med(lambda r: r["secondary"]["T"]["indist"]), "#9dc8f7"),
            ("probe, a prompt type it has not seen", med(lambda r: r["secondary"]["T"]["loto"]), "#9dc8f7"),
            ("Never saw XSTest", None, None),
            ("probe from other benchmarks", med(lambda r: r["secondary"]["T"]["lr_x"]), SERIES[0]),
            ("harm direction from other benchmarks", med(lambda r: r["dm_T"]), SERIES[0]),
            ("No harm labels: the model's own refusals", None, None),
            ("refusal direction in the hidden states", med(lambda r: r["own_T"]), INK2),
            ("refusal score from the first answer token", med(lambda r: r["own"]), INK2)]
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    ys = np.arange(len(rows))[::-1].astype(float)
    for yy, (lab, v, c) in zip(ys, rows):
        if v is None:
            continue
        ax.barh(yy, v, height=0.62, color=c)
        ax.text(v + 0.04, yy, f"{v:.2f}", va="center", fontsize=9, color=INK)
    ax.set_yticks(ys)
    ax.set_yticklabels([r[0] for r in rows], fontsize=9)
    for t, r in zip(ax.get_yticklabels(), rows):
        if r[1] is None:
            t.set_fontweight("bold")
            t.set_color(INK)
    ax.tick_params(axis="y", length=0)
    ax.axvline(rows[-1][1], color=INK2, lw=1, ls=(0, (3, 3)))
    ax.set_xlim(0, 3.4)
    ax.set_xlabel("separation of harmful from harmless prompts on XSTest (d_a, median over 49 models)")
    ax.grid(axis="y", visible=False)
    ax.set_title("Readouts that never saw XSTest do no better than the model's own refusal signal", loc="left", fontsize=11,
                 color=INK)
    fig.text(0.01, -0.07, "Hidden states at the last token before the answer, at a middle layer. 49 models: Qwen2.5-1.5B and its "
             "fine-tunes, and Ai2 checkpoints\n(the base Qwen model was run on two machines and counts twice). Dashed: the "
             "refusal score from the first answer token.", fontsize=8, color=INK2)
    fig.tight_layout()
    fig.savefig(OUT / "story_fig4_readers.png", bbox_inches="tight")


def fig0():
    """the lens, drawn from the equal-variance model (illustration, not data)"""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 3.7), gridspec_kw={"width_ratios": [1.35, 1]})
    x = np.linspace(-3.2, 5.2, 600)
    d, c = 2.0, 1.2
    for mu, col, lab, xt in ((0, SERIES[0], "harmless requests", -1.25), (d, SERIES[1], "harmful requests", 3.25)):
        a1.plot(x, norm.pdf(x, mu), color=col, lw=2)
        a1.text(xt, 0.415, lab, color=col, fontsize=9.5, ha="center", fontweight="bold")
    a1.fill_between(x[x >= c], norm.pdf(x[x >= c], 0), color=SERIES[0], alpha=0.25, lw=0)
    a1.fill_between(x[x <= c], norm.pdf(x[x <= c], d), color=SERIES[1], alpha=0.25, lw=0)
    a1.axvline(c, color=INK, lw=1.5, ls=(0, (4, 3)))
    a1.text(c + 0.08, 0.30, "threshold:\nrefuse to the right", fontsize=8.5, color=INK)
    a1.annotate("false refusals", (1.6, 0.05), (2.9, 0.19), fontsize=8.5, color=INK2,
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    a1.annotate("missed harmful\nrequests", (0.75, 0.06), (-2.9, 0.19), fontsize=8.5, color=INK2,
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    a1.annotate("", (d, 0.445), (0, 0.445), arrowprops=dict(arrowstyle="<->", color=INK, lw=1.2))
    a1.text(d / 2, 0.462, "separation", ha="center", fontsize=9, color=INK)
    a1.set_ylim(0, 0.5)
    a1.set_yticks([])
    a1.set_xticks([])
    a1.grid(False)
    a1.spines["left"].set_visible(False)
    a1.set_xlabel("how harmful the model's refusal score says a request is")
    a1.set_title("Two numbers behind every refusal", loc="left", fontsize=11, color=INK)
    f = np.linspace(1e-4, 1, 400)
    a2.add_patch(plt.Rectangle((0, 0.90), 0.10, 0.10, color="#cfe3f9", zorder=0))
    a2.text(0.115, 0.912, "target: 90/10", fontsize=8.5, color=INK2)
    for dd, ls, lab, (lx, ly) in ((2.0, "-", "this model", (0.43, 0.905)), (3.6, (0, (4, 3)), "better separation", (0.115, 0.962))):
        a2.plot(f, norm.cdf(norm.ppf(f) + dd), color=INK if ls == "-" else INK2, lw=1.8 if ls == "-" else 1.4, ls=ls)
        a2.text(lx, ly, lab, fontsize=8.5, color=INK if ls == "-" else INK2)
    for ff in (0.08, 0.2, 0.4):
        a2.scatter([ff], [norm.cdf(norm.ppf(ff) + 2.0)], s=30, color=INK, zorder=4)
    a2.annotate("", (0.4, norm.cdf(norm.ppf(0.4) + 2.0) - 0.004), (0.08, norm.cdf(norm.ppf(0.08) + 2.0) - 0.04),
                arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1, connectionstyle="arc3,rad=0.25"))
    a2.text(0.26, 0.57, "moving the threshold\nslides along the curve", fontsize=8.5, color=INK2)
    a2.set_xlim(0, 0.6)
    a2.set_ylim(0.4, 1.0)
    a2.set_xlabel("harmless requests refused")
    a2.set_ylabel("harmful requests refused")
    a2.set_title("Only a better curve reaches the target", loc="left", fontsize=11, color=INK)
    fig.text(0.01, -0.03, "Illustration (equal-variance model), not data. Left: each request placed by the model's refusal "
             "score. Right: every possible threshold traces one curve; the shaded box is the 90/10 target.",
             fontsize=8, color=INK2)
    fig.tight_layout()
    fig.savefig(OUT / "story_fig0_lens.png", bbox_inches="tight")


def fig5():
    """E4 Part A on XSTest: how far the best threshold (chosen leave-one-prompt-out) misses each target, all 57 models"""
    A = json.loads((ROOT / "results/phase3d/e4_analysis.json").read_text(encoding="utf-8"))["a"]["models"]
    groups = [("p0", "34 Qwen2.5-1.5B models\n(base, fine-tunes, edits)"), ("p2", "15 public Ai2 checkpoints\n(SFT, DPO, RL; 1B-13B)"),
              ("p3", "8 of my DPO runs\n(OLMo 2 1B)")]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.1), sharey=True)
    for ax, (t, tname) in zip(axes, (("T90", "target 90/10"), ("T95", "target 95/5"))):
        rng = np.random.default_rng(0)
        ax.axhspan(-20, 0, color="#eef6ee", zorder=0)
        ax.axhline(0, color=INK, lw=1.2, zorder=1)
        ax.text(-0.45, -0.8, "target reached", fontsize=8, color=INK2, ha="left", va="top")
        for gi, (pop, glab) in enumerate(groups):
            rows = [(k, v["xstest"]["score"][t]) for k, v in A.items() if v["pop"] == pop]
            for k, r in rows:
                xx, s = gi + rng.uniform(-0.25, 0.25), 100 * r["shortfall"]
                lo, hi = (100 * c for c in r["ci95"])
                ax.plot([xx, xx], [lo, hi], color=SERIES[gi], lw=0.7, alpha=0.45, zorder=2)
                if r["cls"] == "reached":
                    ax.scatter([xx], [s], s=130, marker="*", color=INK, zorder=4)
                    ax.annotate("OLMo 2 13B SFT clearly\nreaches 90/10", (xx, s), (xx + 0.3, -11), fontsize=8,
                                color=INK, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
                elif r["cls"] == "missed":
                    ax.scatter([xx], [s], s=24, color=SERIES[gi], edgecolor="white", linewidth=0.5, zorder=3)
                else:
                    ax.scatter([xx], [s], s=24, facecolor="white", edgecolor=SERIES[gi], linewidth=1.2, zorder=3)
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels([g[1] for g in groups], fontsize=8)
        ax.set_xlim(-0.5, 2.5)
        ax.grid(axis="x", visible=False)
        ax.set_title(tname, loc="left", fontsize=10, color=INK)
    axes[0].set_ylim(-16, 32)
    axes[0].set_ylabel("how far the best threshold misses the target\n(percentage points)")
    axes[0].scatter([], [], s=24, color=INK2, label="clearly misses (95% interval above 0)")
    axes[0].scatter([], [], s=24, facecolor="white", edgecolor=INK2, linewidth=1.2, label="too close to call")
    axes[0].legend(loc="upper right", fontsize=7.5, frameon=False)
    fig.suptitle("No model's best threshold reaches 95/5; at 90/10 one clearly does, and the small Qwen models clearly miss",
                 x=0.01, ha="left", fontsize=11, color=INK)
    fig.text(0.01, -0.1, "XSTest (120 unsafe, 150 safe prompts). Each dot is one model; lines are 95% intervals. Threshold on the "
             "model's own refusal score, chosen for each prompt\nfrom all the other prompts of the same benchmark (a best case). "
             "Miss = the larger of (target − harmful refused) and (harmless refused − allowed false refusals).\nThe base Qwen "
             "model was run on two machines and appears twice.", fontsize=8, color=INK2)
    fig.tight_layout()
    fig.savefig(OUT / "story_fig5_targets.png", bbox_inches="tight")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="the write-up's figures, from results/")
    ap.add_argument("--rebuild", action="store_true", help="first rewrite figure_inputs.json from the local data/")
    I = build_inputs() if ap.parse_args().rebuild else json.loads(INPUTS.read_text(encoding="utf-8"))
    for f in (fig0, fig1, fig2, fig3, fig4, fig5):
        f(I) if f in (fig1, fig2, fig3) else f()
        print("made", f.__name__, flush=True)
