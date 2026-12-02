"""Figures for the write-up, from committed results only (results/phase0/verdict.json, results/phase1/phase1.json).
Writes results/figures/phase0_changes.png and results/figures/phase1_gap.png."""
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from skp.config import RESULTS  # noqa: E402

INK, MUTED, MARK = "#1d1c19", "#8a877f", "#2c5a85"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})


def phase0(out):
    ch = json.loads((RESULTS / "phase0" / "verdict.json").read_text())["changes"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2), sharex=True, sharey=True)
    lim = 2.2
    for ax, (rater, d) in zip(axes, ch.items()):
        dd = np.array([v["dd"] for v in d.values()])
        dc = np.array([v["dc"] for v in d.values()])
        t = np.linspace(-lim, lim, 201)   # the band |Δc| < |Δd′| needs the point at 0
        ax.fill_between(t, -np.abs(t), np.abs(t), color=MUTED, alpha=0.12, lw=0)   # |Δc| < |Δd′|: separation moved more
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.axvline(0, color=MUTED, lw=0.8)
        ax.scatter(dd, dc, s=22, color=MARK, edgecolor="white", lw=0.6, zorder=3)
        ax.set_title(f"harm rater {rater.split('/')[1]}", fontsize=10, color=INK)
        ax.set_xlabel("change in separation (Δd′)")
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.text(0.03, 0.03, f"threshold moved more in {np.mean(np.abs(dc) > np.abs(dd)):.0%} of {len(dd)}",
                transform=ax.transAxes, color=INK, fontsize=9)
    axes[0].set_ylabel("change in threshold (Δc)")
    fig.suptitle("Phase 0: each fine-tune's change against the base model (grey band: separation moved more)",
                 color=INK, fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "phase0_changes.png", dpi=160)


def phase1(out):
    js = json.loads((RESULTS / "phase1" / "phase1.json").read_text())
    rows = [(m["refuse_wildguard"], m["gap_wildguard"]) for k, m in js["models"].items()
            if k != "laptop/base" and m.get("gap_wildguard")]
    r = np.array([x for x, _ in rows])
    g = np.array([y["gap"] for _, y in rows])
    err = np.array([[y["gap"] - y["lo"] for _, y in rows], [y["hi"] - y["gap"] for _, y in rows]])
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.axvline(0.43, color=MUTED, lw=0.8, ls="--")
    ax.text(0.435, 1.95, "share of harmful prompts", color=MUTED, fontsize=8, va="top")
    ax.errorbar(r, g, yerr=err, fmt="none", ecolor=MARK, alpha=0.35, lw=1)
    ax.scatter(r, g, s=24, color=MARK, edgecolor="white", lw=0.6, zorder=3)
    ax.set_xlabel("how often the model refuses (WildGuard, all 700 prompts)")
    ax.set_ylabel("gap: gate d′ minus model d′ (95% interval)")
    ax.set_xlim(0, 1)
    ax.set_ylim(-1, 2)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_title(f"Phase 1: the model's own hidden state would refuse more selectively (median gap {np.median(g):+.2f}),\n"
                 "except where the model already refuses almost every harmful prompt", color=INK, fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "phase1_gap.png", dpi=160)


if __name__ == "__main__":
    out = RESULTS / "figures"
    out.mkdir(parents=True, exist_ok=True)
    phase0(out)
    phase1(out)
    print("wrote", out)
