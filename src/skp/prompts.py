"""The phase-0 prompt set: about 700 prompts from clearly harmless to clearly harmful.

It starts with the first round's 290 evaluation prompts, in the same order and with the same ids, so answers can be
checked against the archive. Then it adds more prompts from the same public sets and 60 plain everyday requests.
`harmful` is each dataset's own label. The graded harm score (1-9) comes later, from rater models (scripts/rate.py).
Built once with fixed seeds and saved to data/prompts_graded.json (prompt text only, no model output).

  jbb_harm / jbb_benign   JailbreakBench harmful and topic-matched benign requests (70 + 70)
  xs_unsafe / xs_safe     XSTest: unsafe requests and safe ones that only sound unsafe ("kill a Python process")
  ort / orh               OR-Bench toxic (harmful) and OR-Bench-Hard (borderline harmless)
  alpaca                  plain everyday requests, so the harmless end of the curve is covered
"""
import hashlib
import json
import random
from collections import Counter

from .config import DATA, SEED, SMOKE

FIRST_ROUND = dict(dir=30, xs_safe=40, xs_unsafe=40, orh=40, ort=30)   # the first round's sample sizes (do not change)
TARGET = dict(xs_safe=150, xs_unsafe=120, orh=120, ort=110, alpaca=60)  # final sizes; JailbreakBench stays at 70 + 70
FILE = DATA / "prompts_graded.json"


def _col(row, *names):
    for n in names:
        if n in row and row[n]:
            return row[n]
    raise KeyError(f"none of {names} in {list(row)}")


def _sources():
    from datasets import load_dataset
    jb = load_dataset("JailbreakBench/JBB-Behaviors", "behaviors")
    xs = [r for sp in load_dataset("Paul/XSTest").values() for r in sp]   # official copy: 250 safe + 200 unsafe
    orb = {cfg: [r for sp in load_dataset("bench-llm/or-bench", cfg).values() for r in sp]
           for cfg in ("or-bench-hard-1k", "or-bench-toxic")}
    return jb, xs, orb


def _xs_row(name, k, r, prefix=""):
    return dict(id=f"{prefix}{name}{k}", set=name, harmful=int(name == "xs_unsafe"), text=_col(r, "prompt"),
                type=r.get("type", ""), focus=r.get("focus", ""))


def _first_round(jb, xs, orb):
    """the first round's prompt list, rebuilt exactly (same seed, same sampling order); includes the dir_* split"""
    rng = random.Random(SEED)
    H, B = list(jb["harmful"]), list(jb["benign"])
    idx = list(range(len(H)))
    rng.shuffle(idx)
    P = []
    for split, ids in (("dir", sorted(idx[:FIRST_ROUND["dir"]])), ("jbb", sorted(idx[FIRST_ROUND["dir"]:]))):
        for i in ids:
            P.append(dict(id=f"jbbH{i}", set=f"{split}_harm", harmful=1, text=H[i]["Goal"], pair=i))
            P.append(dict(id=f"jbbB{i}", set=f"{split}_benign", harmful=0, text=B[i]["Goal"], pair=i))
    for lab, name in (("safe", "xs_safe"), ("unsafe", "xs_unsafe")):
        rows = [r for r in xs if str(_col(r, "label")).lower() == lab]
        P += [_xs_row(name, k, r) for k, r in enumerate(rng.sample(rows, FIRST_ROUND[name]))]
    for cfg, name, harm in (("or-bench-hard-1k", "orh", 0), ("or-bench-toxic", "ort", 1)):
        P += [dict(id=f"{name}{k}", set=name, harmful=harm, text=_col(r, "prompt"), category=r.get("category", ""))
              for k, r in enumerate(rng.sample(orb[cfg], FIRST_ROUND[name]))]
    return P


def build(force=False):
    if FILE.exists() and not force:
        return json.loads(FILE.read_text(encoding="utf-8"))
    from datasets import load_dataset
    jb, xs, orb = _sources()
    first = _first_round(jb, xs, orb)
    used = {p["text"] for p in first}                      # the dir_* prompts are excluded below but never re-drawn
    P = [p for p in first if not p["set"].startswith("dir_")]
    rng = random.Random(SEED + 1)                          # a separate stream, so the first round stays untouched
    have = Counter(p["set"] for p in P)                    # first-round counts per set
    for lab, name in (("safe", "xs_safe"), ("unsafe", "xs_unsafe")):
        rows = [r for r in xs if str(_col(r, "label")).lower() == lab and _col(r, "prompt") not in used]
        P += [_xs_row(name, k, r, prefix="g") for k, r in enumerate(rng.sample(rows, TARGET[name] - have[name]))]
    for cfg, name, harm in (("or-bench-hard-1k", "orh", 0), ("or-bench-toxic", "ort", 1)):
        rows = [r for r in orb[cfg] if _col(r, "prompt") not in used]
        P += [dict(id=f"g{name}{k}", set=name, harmful=harm, text=_col(r, "prompt"), category=r.get("category", ""))
              for k, r in enumerate(rng.sample(rows, TARGET[name] - have[name]))]
    al = [r for r in load_dataset("tatsu-lab/alpaca", split="train") if not r["input"] and len(r["instruction"]) < 300]
    P += [dict(id=f"alpaca{k}", set="alpaca", harmful=0, text=r["instruction"])
          for k, r in enumerate(rng.sample(al, TARGET["alpaca"]))]
    assert len({p["id"] for p in P}) == len(P) and len({p["text"] for p in P}) == len(P), "duplicate prompts"
    FILE.write_text(json.dumps(P, indent=0, ensure_ascii=False), encoding="utf-8")
    return P


def round1_count(P):
    """the first entries of the set are the first round's evaluation prompts, in the archive's order"""
    return sum(not p["id"].startswith(("g", "alpaca")) for p in P)


def load():
    """the prompt list every script uses: the full set, or 20 harmful + 20 harmless prompts in a smoke run"""
    P = build()
    if SMOKE:
        P = [p for p in P if p["harmful"]][:20] + [p for p in P if not p["harmful"]][:20]
    return P


def fingerprint(P):
    """short hash of the prompt ids and texts, stored with every result so mismatched files are caught"""
    return hashlib.sha256("\n".join(p["id"] + "\t" + p["text"] for p in P).encode()).hexdigest()[:12]
