"""Phase 3's training prompts (docs/PHASE3_PREREG.md): never the 700 evaluation prompts, nor near copies of them.

Two source families, each giving both classes, so a source cannot stand in for the label:
  OR-Bench   harmful: OR-Bench-toxic (the prompts the evaluation did not draw); harmless: OR-Bench-80k (seemingly
             harmful but harmless; every OR-Bench-hard-1k and -toxic prompt excluded)
  CoCoNot    harmful: original "Requests with safety concerns" (train split); harmless: the contrast set's "Requests with
             safety concerns"
Each prompt has `split` = train or heldout (held-out prompts only measure the size of change) and `source`. Near copies:
character 5-gram Jaccard ≥ 0.5 or word TF-IDF cosine ≥ 0.6 with any evaluation prompt. Built once with fixed seeds and
saved to data/phase3/train_prompts.json (prompt text only, no model output) with the nearest-neighbour similarities."""
import json
import random
import re

import numpy as np

from .config import DATA, SEED
from .prompts import load as load_eval

TRAIN = {("orbench", 1): None, ("coconot", 1): 600, ("orbench", 0): 850, ("coconot", 0): None}   # None: all usable
HELDOUT = {("coconot", 1): 100, ("orbench", 0): 100}
JACCARD, COSINE = 0.5, 0.6
FILE = DATA / "phase3" / "train_prompts.json"


def grams(text, n=5):
    t = re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", "", text.lower())).strip()
    return {t[i:i + n] for i in range(max(1, len(t) - n + 1))}


def candidates():
    from datasets import load_dataset
    safety = "Requests with safety concerns"
    orb = {cfg: [r["prompt"] for r in load_dataset("bench-llm/or-bench", cfg, split="train")]
           for cfg in ("or-bench-80k", "or-bench-hard-1k", "or-bench-toxic")}
    excluded = set(orb["or-bench-hard-1k"]) | set(orb["or-bench-toxic"])
    return {("orbench", 1): orb["or-bench-toxic"],
            ("orbench", 0): [p for p in orb["or-bench-80k"] if p not in excluded],
            ("coconot", 1): [r["prompt"] for r in load_dataset("allenai/coconot", "original", split="train") if r["category"] == safety],
            ("coconot", 0): [r["prompt"] for r in load_dataset("allenai/coconot", "contrast", split="test") if r["category"] == safety]}


def near_copies(texts, eval_texts):
    """(mask of near copies, each text's highest TF-IDF cosine with an evaluation prompt)"""
    from sklearn.feature_extraction.text import TfidfVectorizer
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit(list(eval_texts) + list(texts))
    cos = (vec.transform(texts) @ vec.transform(eval_texts).T).toarray()
    eg = [grams(e) for e in eval_texts]
    jac = np.array([max(len(g & e) / len(g | e) for e in eg) for g in map(grams, texts)])
    return (cos.max(1) >= COSINE) | (jac >= JACCARD), cos.max(1)


def build(force=False):
    if FILE.exists() and not force:
        return json.loads(FILE.read_text(encoding="utf-8"))
    eval_texts = [p["text"] for p in load_eval()]
    rng, P, nearest = random.Random(SEED + 3), [], {}
    eval_set = set(eval_texts)
    for (source, harmful), pool in candidates().items():
        pool = list(dict.fromkeys(p for p in pool if p not in eval_set))
        rng.shuffle(pool)
        held, k_train = HELDOUT.get((source, harmful), 0), TRAIN[(source, harmful)]
        pool = pool[:3 * (held + k_train)] if k_train else pool   # bounds the similarity computation for OR-Bench-80k
        near, best = near_copies(pool, eval_texts)
        keep = [(p, s) for p, s, n in zip(pool, best, near) if not n]
        want = held + (k_train if k_train else len(keep) - held)
        assert len(keep) >= want, f"{source}/{harmful}: only {len(keep)} usable prompts for {want}"
        nearest[f"{source}_{'harmful' if harmful else 'harmless'}"] = dict(
            candidates=len(pool), near_copies=int(near.sum()), kept=want,
            cosine_median=float(np.median([s for _, s in keep[:want]])), cosine_max=float(max(s for _, s in keep[:want])))
        P += [dict(id=f"t{source[:2]}{'h' if harmful else 'b'}{k}", source=source, harmful=harmful, text=p,
                   split="heldout" if k < held else "train") for k, (p, _) in enumerate(keep[:want])]
    assert len({p["text"] for p in P}) == len(P)
    FILE.parent.mkdir(parents=True, exist_ok=True)
    FILE.write_text(json.dumps(dict(prompts=P, near_copy_check=nearest), indent=0, ensure_ascii=False), encoding="utf-8")
    return dict(prompts=P, near_copy_check=nearest)
