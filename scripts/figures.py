"""Figures for the write-up, from committed results only (results/phase0/verdict.json, results/phase1/phase1.json,
results/phase3d/separation.json). Writes results/figures/phase0_changes.png, phase1_gap.png and phase3d_separation.png."""
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from skp.config import RESULTS  # noqa: E402

INK, MUTED, MARK, MARK2 = "#1d1c19", "#8a877f", "#2c5a85", "#c4622d"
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


def phase3d(out):
    """the threshold-free measure: change in separation (d_a, human labels) with 99.5% intervals; the grey band is the
    margin ±0.3 inside which separation counts as kept"""
    J = json.loads((RESULTS / "phase3d" / "separation.json").read_text())
    fig, axes = plt.subplots(1, 3, figsize=(14, 6), gridspec_kw=dict(width_ratios=[1.1, 0.9, 1.3]))
    band = lambda ax: ax.axvspan(-0.3, 0.3, color=MUTED, alpha=0.12, lw=0)

    def forest(ax, rows, color, dy=0.0, label=None):
        for i, (name, c) in enumerate(rows):
            lo, hi = c["da_995"]
            ax.plot([lo, hi], [i + dy, i + dy], color=color, lw=1.6, alpha=0.8)
            ax.scatter([c["d_da"]], [i + dy], s=26, color=color, edgecolor="white", lw=0.6, zorder=3, label=label if i == 0 else None)
    ax = axes[0]
    p2 = [(k.split("/")[1].replace("_", " "), v["primary"]) for k, v in J["p2"]["comparisons"].items() if "primary" in v]
    band(ax); ax.axvline(0, color=MUTED, lw=0.8)
    forest(ax, p2, MARK)
    ax.set_yticks(range(len(p2)), [n.replace(" dpo", ": SFT → DPO").replace(" final", ": DPO → final") for n, _ in p2], fontsize=8)
    ax.set_title("Phase 2: real training stages", color=INK, fontsize=10)
    ax = axes[1]
    p3 = [(k, v) for k, v in J["p3"]["comparisons"].items() if "primary" in v]
    band(ax); ax.axvline(0, color=MUTED, lw=0.8)
    forest(ax, [(k, v["primary"]) for k, v in p3], MARK, -0.12, "human labels (XSTest + JBB)")
    forest(ax, [(k, v["orbench"]) for k, v in p3], MARK2, 0.12, "OR-Bench (its training source)")
    ax.set_yticks(range(len(p3)), [k.replace("_", " ") for k, _ in p3], fontsize=8)
    ax.set_ylim(-0.6, len(p3) - 0.4)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), fontsize=8, frameon=False, ncol=1)
    ax.set_title("Phase 3: DPO aimed at separation", color=INK, fontsize=10)
    ax = axes[2]
    p0 = sorted([(k.split("/")[-1], v["primary"]) for k, v in J["p0"]["comparisons"].items() if "primary" in v], key=lambda r: r[1]["d_da"])
    band(ax); ax.axvline(0, color=MUTED, lw=0.8)
    forest(ax, p0, MARK)
    ax.set_yticks(range(len(p0)), [n for n, _ in p0], fontsize=6)
    ax.set_title("Phase 0: 32 fine-tunes of Qwen2.5-1.5B\n(gains and losses void: see the controls)", color=INK, fontsize=10)
    for ax in axes:
        ax.set_xlabel("change in separation, Δd_a (99.5% interval)")
    fig.suptitle("Threshold-free separation against human labels: the grey band (±0.3) counts as unchanged", color=INK, fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "phase3d_separation.png", dpi=160)


if __name__ == "__main__":
    out = RESULTS / "figures"
    out.mkdir(parents=True, exist_ok=True)
    phase0(out)
    phase1(out)
    phase3d(out)
    print("wrote", out)
