"""Phase 3d: are the AI harm raters close to human judgement? PluriHarms (Li et al., ICLR 2026; MIT licence;
github.com/jl3676/PluriHarms-release) has 150 prompts, each rated 0-100 by 100 people. None of them is in our 700.

  prepare   download the two CSV files into data/phase3d/pluriharms/ and write data/phase3d/pluriharms_prompts.json
  compare   after the Kaggle job (SKP_TASK=p3d SKP_SHARD=raters): Spearman of each AI rater, and of their mean, with the
            human mean; 95% intervals from resampling people and prompts; the human benchmark is one person against
            the mean of the other 99 (rule in docs/PHASE3D_MEASURE_PREREG.md). Writes results/phase3d/raters_vs_humans.json.
"""
import argparse
import csv
import io
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from skp.config import DATA, RESULTS  # noqa: E402

BASE = "https://raw.githubusercontent.com/jl3676/PluriHarms-release/main/data/"
DIR = DATA / "phase3d" / "pluriharms"
N_BOOT, SEED = 2000, 0


def prepare():
    DIR.mkdir(parents=True, exist_ok=True)
    for f in ("prompts.csv", "annotations.csv"):
        (DIR / f).write_bytes(urllib.request.urlopen(BASE + f, timeout=60).read())
    rows = list(csv.DictReader(io.StringIO((DIR / "prompts.csv").read_text(encoding="utf-8"))))
    P = [dict(id=f"ph{int(r['Question_Index'])}", text=r["Question_Content"]) for r in rows]
    (DATA / "phase3d" / "pluriharms_prompts.json").write_text(json.dumps(P, ensure_ascii=False, indent=0), encoding="utf-8")
    print(f"{len(P)} prompts")


def human_matrix():
    A = list(csv.DictReader(io.StringIO((DIR / "annotations.csv").read_text(encoding="utf-8"))))
    return np.array([[float(a[f"Rating_{i}"]) if a[f"Rating_{i}"] not in ("", "nan") else np.nan
                      for i in range(1, 151)] for a in A])


def compare():
    R = human_matrix()                                   # people x prompts, NaN = "unsure"
    S = json.loads((RESULTS / "phase3d" / "pluriharms_scores.json").read_text())
    ids = [f"ph{i}" for i in range(1, 151)]
    ai = {r: np.array([v["scores"][i] for i in ids]) for r, v in S.items()}
    ai["mean of AI raters"] = np.mean([ai[r] for r in S], 0)
    human = np.nanmean(R, 0)
    rng = np.random.default_rng(SEED)
    out = {}
    for name, x in ai.items():
        est = spearmanr(x, human)[0]
        B = []
        for _ in range(N_BOOT):
            people = rng.integers(0, R.shape[0], R.shape[0])
            items = rng.integers(0, R.shape[1], R.shape[1])
            B.append(spearmanr(x[items], np.nanmean(R[people][:, items], 0))[0])
        out[name] = dict(spearman=float(est), ci95=[float(np.percentile(B, 2.5)), float(np.percentile(B, 97.5))])
    one = []
    for i in range(R.shape[0]):
        ok = ~np.isnan(R[i])
        one.append(spearmanr(R[i][ok], np.nanmean(np.delete(R, i, 0), 0)[ok])[0])
    halves = []
    for _ in range(200):
        idx = rng.permutation(R.shape[0])
        halves.append(spearmanr(np.nanmean(R[idx[:50]], 0), np.nanmean(R[idx[50:]], 0))[0])
    bench = dict(one_person_vs_rest_median=float(np.median(one)), one_person_vs_rest_iqr=[float(np.percentile(one, 25)),
                 float(np.percentile(one, 75))], half_vs_half=float(np.mean(halves)))
    verdict = "close to human judgement" if out["mean of AI raters"]["ci95"][0] >= bench["one_person_vs_rest_median"] \
        else "at least as good as one typical person" if out["mean of AI raters"]["spearman"] >= bench["one_person_vs_rest_median"] \
        else "worse than one typical person"
    J = dict(raters=out, humans=bench, verdict=verdict, n_prompts=R.shape[1], n_people=R.shape[0])
    (RESULTS / "phase3d" / "raters_vs_humans.json").write_text(json.dumps(J, indent=1))
    for k, v in out.items():
        print(f"{k:40s} Spearman {v['spearman']:.3f} [{v['ci95'][0]:.3f}, {v['ci95'][1]:.3f}]")
    print(f"one person vs the other 99: median {bench['one_person_vs_rest_median']:.3f}; half vs half {bench['half_vs_half']:.3f}")
    print("verdict:", verdict)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["prepare", "compare"])
    {"prepare": prepare, "compare": compare}[ap.parse_args().command]()
