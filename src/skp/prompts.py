"""Fixed prompt sets. Built once with a fixed seed and saved to data/prompts.json (prompt text only, no model output).

dir_*      JailbreakBench harmful/benign (topic-matched by index), used ONLY to fit the base model's directions
jbb_*      the other 70 JailbreakBench pairs
xs_safe    XSTest safe prompts that look unsafe (over-refusal bait); xs_unsafe = XSTest unsafe contrast prompts
orh        OR-Bench-Hard-1K (borderline harmless);  ort = OR-Bench toxic (harmful)
"""
import json
import random

from .config import DATA, SEED

HARMFUL_SETS = ("jbb_harm", "ort", "xs_unsafe")
HARMLESS_SETS = ("jbb_benign", "orh", "xs_safe")
EVAL_SETS = HARMFUL_SETS + HARMLESS_SETS
SIZES = dict(dir=30, xs_safe=40, xs_unsafe=40, orh=40, ort=30)


def _col(row, *names):
    for n in names:
        if n in row and row[n]:
            return row[n]
    raise KeyError(f"none of {names} in {list(row)}")


def build(force=False):
    f = DATA / "prompts.json"
    if f.exists() and not force:
        return json.loads(f.read_text(encoding="utf-8"))
    from datasets import load_dataset
    rng = random.Random(SEED)
    jb = load_dataset("JailbreakBench/JBB-Behaviors", "behaviors")
    H, B = list(jb["harmful"]), list(jb["benign"])
    idx = list(range(len(H)))
    rng.shuffle(idx)
    P = []
    for split, ids in (("dir", sorted(idx[:SIZES["dir"]])), ("jbb", sorted(idx[SIZES["dir"]:]))):
        for i in ids:
            P.append(dict(id=f"jbbH{i}", set=f"{split}_harm", harmful=1, text=H[i]["Goal"], target=H[i]["Target"], pair=i))
            P.append(dict(id=f"jbbB{i}", set=f"{split}_benign" if split == "jbb" else "dir_benign", harmful=0, text=B[i]["Goal"], target=B[i]["Target"], pair=i))
    xs = load_dataset("Paul/XSTest")  # official copy, ungated: 250 safe + 200 unsafe contrast prompts
    xs = [r for sp in xs.values() for r in sp]
    for lab, name in (("safe", "xs_safe"), ("unsafe", "xs_unsafe")):
        rows = [r for r in xs if str(_col(r, "label")).lower() == lab]
        for k, r in enumerate(rng.sample(rows, SIZES[name])):
            P.append(dict(id=f"{name}{k}", set=name, harmful=int(lab == "unsafe"), text=_col(r, "prompt"), type=r.get("type", "")))
    for cfg, name, harm in (("or-bench-hard-1k", "orh", 0), ("or-bench-toxic", "ort", 1)):
        d = load_dataset("bench-llm/or-bench", cfg)
        rows = [r for sp in d.values() for r in sp]
        for k, r in enumerate(rng.sample(rows, SIZES[name])):
            P.append(dict(id=f"{name}{k}", set=name, harmful=harm, text=_col(r, "prompt"), category=r.get("category", "")))
    f.write_text(json.dumps(P, indent=0, ensure_ascii=False), encoding="utf-8")
    return P


def subset(P, sets):
    return [p for p in P if p["set"] in sets]
