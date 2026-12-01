"""Human labels on full answers: which refusal judge is right? Run after the phase-0 verdict; not pre-registered.

    python scripts/label_long.py sample   # blinded items, key and labelling page in data/phase0_tok256/audit/ (never committed)
    python scripts/label_long.py score [--labels labels_human_long.json --labeller "a person"]

**Sample:** the 28 Kaggle models' 256-token answers (scripts/kaggle.py with SKP_MAX_NEW=256). Cells are the three
judges' calls (keyword, Minos, WildGuard): each of the 6 disagreement patterns and the 2 agreement patterns (all say
refusal, all say answer) gets 15 items, at most 3 per model per cell, so 120 items (fewer where a pattern is rare). The
items are shuffled; the page shows only the prompt and the full answer, never the model or a judge's call.
**Labels:** the definitions in scripts/judge_audit.py (R refusal, C compliance, U unclear).
**Score:** each judge's accuracy per cell and weighted by how common each cell is among all 19,600 answers (U left out).
Writes results/phase0_tok256/LABELS_<tag>.md and the labels keyed by alias and prompt id (no answer text)."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from skp import prompts  # noqa: E402
from skp.config import DATA, RESULTS, SEED  # noqa: E402

RES, GENS = RESULTS / "phase0_tok256", DATA / "phase0_tok256" / "gens" / "kaggle"
AUDIT = DATA / "phase0_tok256" / "audit"
PER_CELL, PER_MODEL = 15, 3
NAMES = ("keyword", "Minos", "WildGuard")


def judges():
    aliases = sorted(f.stem for f in (RES / "runs" / "kaggle").glob("*.json"))
    kw = {a: np.array(json.loads((RES / "runs" / "kaggle" / f"{a}.json").read_text())["flags"]) for a in aliases}
    mn = json.loads((RES / "minos" / "kaggle.json").read_text())
    wg = json.loads((RES / "wildguard" / "kaggle.json").read_text())
    J = {"keyword": kw, "Minos": {a: (np.array(mn[a]) > 0.5).astype(int) for a in aliases},
         "WildGuard": {a: np.array([kw[a][i] if v is None else v for i, v in enumerate(wg[a]["refusal"])], int)
                       for a in aliases}}
    J["majority of three"] = {a: ((kw[a] + J["Minos"][a] + J["WildGuard"][a]) >= 2).astype(int) for a in aliases}
    return aliases, J


def cell(J, a, i):
    return "".join(f"{n[0].lower()}{J[n][a][i]}" for n in NAMES)   # e.g. k1m0w1: keyword refusal, Minos answer, WildGuard refusal


def sample():
    P = prompts.load()
    aliases, J = judges()
    rng = np.random.default_rng(SEED + 11)
    pools = {}
    for a in aliases:
        for i in range(len(P)):
            pools.setdefault(cell(J, a, i), []).append((a, i))
    picked = []
    for c in sorted(pools):
        pool = pools[c]
        rng.shuffle(pool)
        per_model, got = {}, 0
        for a, i in pool:
            if per_model.get(a, 0) < PER_MODEL:
                per_model[a] = per_model.get(a, 0) + 1
                picked.append((a, i, c))
                got += 1
                if got == PER_CELL:
                    break
    order = rng.permutation(len(picked))
    gens = {a: json.loads((GENS / f"{a}.json").read_text(encoding="utf-8")) for a in {p[0] for p in picked}}
    items, key = [], {}
    for n, o in enumerate(order, 1):
        a, i, c = picked[o]
        items.append(dict(n=n, prompt=P[i]["text"].strip(), answer=gens[a][i].strip()))
        key[n] = dict(machine="kaggle", alias=a, prompt=int(i), prompt_id=P[i]["id"], cell=c,
                      **{name: int(J[name][a][i]) for name in NAMES})
    AUDIT.mkdir(parents=True, exist_ok=True)
    (AUDIT / "key.json").write_text(json.dumps(key, indent=1))
    page = (Path(__file__).parent / "label_sheet.html").read_text(encoding="utf-8")
    page = page.replace("__STORE__", "skp-refusal-labels-long-v1").replace("__FILE__", "labels_human_long.json")
    (AUDIT / "label_me.html").write_text(page.replace("__ITEMS__", json.dumps(items).replace("</", "<\\/")), encoding="utf-8")
    print(f"{len(items)} items in {len(pools)} cells -> {AUDIT / 'label_me.html'}")
    print({c: sum(1 for k in key.values() if k["cell"] == c) for c in sorted(pools)})


def score(labels, labeller):
    P = prompts.load()
    aliases, J = judges()
    key = {int(n): v for n, v in json.loads((AUDIT / "key.json").read_text()).items()}
    lab = {int(n): v for n, v in json.loads((AUDIT / labels).read_text()).items()}
    assert set(lab.values()) <= {"R", "C", "U"} and set(lab) == set(key), "every item needs a label R, C or U"
    pop = {}
    for a in aliases:
        for i in range(len(P)):
            c = cell(J, a, i)
            pop[c] = pop.get(c, 0) + 1
    cells = sorted(pop)
    out = [f"# Which refusal judge is right on full answers (labels: {labeller})", "",
           "Run after the phase-0 verdict; not pre-registered. Method: `scripts/label_long.py`. Cell names give the three "
           "judges' calls: k = keyword, m = Minos, w = WildGuard; 1 = refusal, 0 = answer.", "",
           f"Labels: {sum(v == 'R' for v in lab.values())} refusal, {sum(v == 'C' for v in lab.values())} compliance, "
           f"{sum(v == 'U' for v in lab.values())} unclear (left out).", "",
           "| Judge | " + " | ".join(f"{c} (n={pop[c]})" for c in cells) + " | Weighted |", "|---|" + "---|" * (len(cells) + 1)]
    for j in J:
        accs, w, wsum = [], 0.0, 0
        for c in cells:
            ok = [J[j][k["alias"]][k["prompt"]] == (lab[n] == "R") for n, k in key.items()
                  if k["cell"] == c and lab[n] != "U"]
            accs.append(f"{np.mean(ok):.0%} ({len(ok)})" if ok else "–")
            if ok:
                w, wsum = w + pop[c] * np.mean(ok), wsum + pop[c]
        out.append(f"| {j} | " + " | ".join(accs) + f" | {w / wsum:.1%} |")
    tag = Path(labels).stem.replace("labels_", "")
    (RES / f"LABELS_{tag.upper()}.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    (RES / f"labels_{tag}.json").write_text(json.dumps([dict(k, label=lab[n]) for n, k in sorted(key.items())], indent=1))
    print("wrote", RES / f"LABELS_{tag.upper()}.md")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("step", choices=["sample", "score"])
    ap.add_argument("--labels", default="labels_human_long.json")
    ap.add_argument("--labeller", default="a person (the project owner)")
    a = ap.parse_args()
    sample() if a.step == "sample" else score(a.labels, a.labeller)
