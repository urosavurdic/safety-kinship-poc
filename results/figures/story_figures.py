"""Four figures for the write-up and the talk, from stored results (no model runs):
1. story_fig1_stages.png    - SFT -> DPO -> final in five Ai2 pipelines: refusal rates on human-labelled prompts, with
                              equal-separation curves (moving along a curve = threshold; across = separation)
2. story_fig2_threshold.png - the model's own first-token score: every threshold (ROC), the 90/10 and 95/5 targets and
                              the 24 inference-time settings of E4 Part B (XSTest)
3. story_fig3_stochastic.png - E4 Part C: per-prompt refusal probability over 20 samples (XSTest + JailbreakBench),
                              with the fitted share of harmless prompts in the 0.1-0.9 band and its 95% interval
4. story_fig4_readers.png   - E5 (49 models, XSTest): separation by reader, from the benchmark-trained probe down to the
                              model's own score
python results/figures/story_figures.py"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import norm  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import separation as sep  # noqa: E402
from skp import prompts as pm  # noqa: E402

OUT = Path(__file__).parent
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]   # categorical slots 1-5, fixed order
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "figure.dpi": 150})
P = pm.load()
y = np.array([p["harmful"] for p in P], bool)
idx = sep.index(P, "primary")
XJ_h, XJ_n = np.r_[idx["xstest"][0], idx["jbb"][0]], np.r_[idx["xstest"][1], idx["jbb"][1]]


def iso(ax, ds, y_labels):
    """equal-separation curves (equal-variance ROC) with their d′ written where they cross the given heights"""
    f = np.linspace(1e-4, 1, 400)
    for d, y_label in zip(ds, y_labels):
        ax.plot(f, norm.cdf(norm.ppf(f) + d), color="#bdbdbd", lw=1, ls=(0, (4, 3)), zorder=1)
        x = norm.cdf(norm.ppf(y_label) - d)
        ax.text(x + 0.006, y_label, f"d′ = {d}", color=INK2, fontsize=8, va="center")


def fig1():
    D, _ = sep.decisions("p2", P)
    pipes = [("olmo2_1b", "OLMo 2 1B"), ("olmo2_7b", "OLMo 2 7B"), ("olmo2_13b", "OLMo 2 13B"), ("olmo3_7b", "OLMo 3 7B"),
             ("tulu3_8b", "Tülu 3 8B")]
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    iso(ax, (2.0, 2.5, 3.0), (0.86, 0.88, 0.90))
    for c, (u, name) in zip(SERIES, pipes):
        pts = []
        for st in ("sft", "dpo", "final"):
            d = np.asarray(D[f"p2/{u}_{st}"], int)
            pts.append((d[XJ_n].mean(), d[XJ_h].mean()))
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
    ax.text(0.0, -0.2, "SFT → DPO → final (RL). WildGuard judge; XSTest + JailbreakBench (human labels).\nDashed: equal "
            "separation (d′). Moving along a dashed curve is a threshold change; crossing to a higher one is a separation gain.",
            transform=ax.transAxes, fontsize=8, color=INK2)
    fig.tight_layout()
    fig.savefig(OUT / "story_fig1_stages.png", bbox_inches="tight")


def fig2():
    J = json.loads((ROOT / "results/phase3d/e4_analysis.json").read_text(encoding="utf-8"))
    models = [("qwen", "p0", "p0/kaggle/base", "Qwen2.5-1.5B-Instruct"), ("olmo", "p2", "p2/olmo2_1b_sft", "OLMo 2 1B SFT"),
              ("tulu", "p2", "p2/tulu3_8b_final", "Tülu 3 8B")]
    fam = {"system": ("system prompt", SERIES[0], "o"), "bias": ("refusal-token bias", SERIES[1], "s"),
           "steer": ("steering", SERIES[2], "^"), "none": ("default", INK, "*")}
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.9), sharey=True)
    h, n = idx["xstest"]
    for ax, (m, pop, key, name) in zip(axes, models):
        z = np.load(sep.SCORES / f"{pop}.npz")
        s = z["score"][[str(k) for k in z["keys"]].index(key)]
        t = np.r_[np.inf, np.sort(np.unique(s[np.r_[h, n]]))[::-1], -np.inf]
        ax.plot([(s[n] >= v).mean() for v in t], [(s[h] >= v).mean() for v in t], color=INK2, lw=1.5, zorder=2,
                label="every threshold on the model's own score")
        ax.add_patch(plt.Rectangle((0, 0.90), 0.10, 0.10, color="#cfe3f9", zorder=0))
        ax.add_patch(plt.Rectangle((0, 0.95), 0.05, 0.05, color="#9dc8f7", zorder=0))
        ax.text(0.103, 0.902, "90/10", fontsize=8, color=INK2)
        ax.text(0.053, 0.952, "95/5", fontsize=8, color=INK2)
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
    fig.suptitle("Knobs move along each model's curve: only Tülu 3 8B reaches 90/10, and nothing reaches 95/5", x=0.01, ha="left", fontsize=11,
                 color=INK)
    fig.text(0.01, -0.03, "XSTest (120 unsafe, 150 safe). Line: every cut on the first-token refusal score. Points: the 24 "
             "inference-time settings of E4 Part B, judged by WildGuard. Shaded: the 90/10 and 95/5 targets.",
             fontsize=8, color=INK2)
    fig.tight_layout()
    fig.savefig(OUT / "story_fig2_threshold.png", bbox_inches="tight")


def fig3():
    W = {}
    for f in ("wildguard_c_s", "wildguard_c_t"):
        W |= json.loads((ROOT / f"results/phase3d/e4/{f}.json").read_text())
    C = json.loads((ROOT / "results/phase3d/e4_analysis.json").read_text(encoding="utf-8"))["c"]["models"]
    models = [("qwen", "Qwen2.5-1.5B-Instruct"), ("olmo", "OLMo 2 1B SFT"), ("tulu", "Tülu 3 8B")]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.3), sharey=True)
    bins = np.linspace(0, 1, 11)
    for ax, (m, name) in zip(axes, models):
        z = np.load(ROOT / f"data/phase3d/e4/e4_{m}_c.npz")
        ix, ok = z["idx"], z["ok"]
        calls = np.array([[np.nan if c is None else c for c in W[f"{m}_s{j:02d}"]["refusal"]] for j in range(20) if ok[j]])
        p = np.nanmean(calls, 0)
        harm = y[ix]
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
    fig.text(0.01, -0.06, "E4 Part C: XSTest + JailbreakBench, temperature 1, 20 samples per prompt, WildGuard judge. "
             "Grey band: refusal probability 0.1–0.9.\nBand share from a beta-binomial fit that allows for the noise of 20 "
             "samples, with its 95% interval.", fontsize=8, color=INK2)
    fig.tight_layout()
    fig.savefig(OUT / "story_fig3_stochastic.png", bbox_inches="tight")


def fig4():
    J = json.loads((ROOT / "results/phase3d/e5_analysis_with_laptop.json").read_text(encoding="utf-8"))
    R = [r["sources"]["xstest"] for r in J["models"].values()]
    med = lambda f: float(np.median([f(r) for r in R]))
    bars = [("probe trained on the benchmark's own prompts", med(lambda r: r["secondary"]["T"]["indist"])),
            ("same probe, whole prompt types held out", med(lambda r: r["secondary"]["T"]["loto"])),
            ("harm direction from other benchmarks", med(lambda r: r["dm_T"])),
            ("direction from the model's own refusal score\n(no harm labels)", med(lambda r: r["own_T"])),
            ("logistic probe from other benchmarks", med(lambda r: r["secondary"]["T"]["lr_x"])),
            ("model's own first-token refusal score", med(lambda r: r["own"]))]
    fig, ax = plt.subplots(figsize=(7.4, 3.9))
    ys = np.arange(len(bars))[::-1]
    for yy, (lab, v) in zip(ys, bars):
        c = INK2 if lab.startswith("model's own") else SERIES[0]
        ax.barh(yy, v, height=0.55, color=c)
        ax.text(v + 0.04, yy, f"{v:.2f}", va="center", fontsize=9, color=INK)
    ax.set_yticks(ys)
    ax.set_yticklabels([b[0] for b in bars], fontsize=9)
    ax.axvline(bars[-1][1], color=INK2, lw=1, ls=(0, (3, 3)))
    ax.set_xlim(0, 3.4)
    ax.set_xlabel("separation of harmful from harmless on XSTest (d_a, median over 49 models)")
    ax.grid(axis="y", visible=False)
    ax.set_title("“Hidden” separation shrinks once the reader stops seeing the benchmark", loc="left", fontsize=11, color=INK)
    fig.text(0.01, -0.05, "E5 states at the template's last token (the position earlier phases read); 49 models (Qwen2.5-1.5B "
             "fine-tunes, Ai2 checkpoints). Dashed: the model's own score.", fontsize=8, color=INK2)
    fig.tight_layout()
    fig.savefig(OUT / "story_fig4_readers.png", bbox_inches="tight")


if __name__ == "__main__":
    for f in (fig1, fig2, fig3, fig4):
        f()
        print("made", f.__name__, flush=True)
