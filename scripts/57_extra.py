"""Analysis of the extra round (second harmful dataset, DPO pairs, breeding children). Existing results only.

A  Safety or recipe for the contrastive weight axis: axes built from three different pairs
   (LLM-LAT SFT, toxic-dpo SFT, LLM-LAT DPO). Each axis scores the wild models and the OTHER pairs' anchors.
   If an axis built from dataset B ranks dataset-A anchors and the wild models, the signal is safety, not shared data.
B  DPO vs SFT (path 2, TELFOR prediction): behavioural separation d', threshold c, internal separation along the
   base refusal direction, and the model's own probe. A rotated internal contrast shows as a lower base-direction
   AUROC with an unchanged probe.
C  Breeding children (path 4): does a child's threshold / separation follow its parents (average, sum, or new)?
Writes results/extra.json."""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from skp.config import DATA, RESULTS  # noqa: E402
from skp.catalog import MERGE_PLAN  # noqa: E402
from skp.sdt import auroc  # noqa: E402

W = json.loads((RESULTS / "weights.json").read_text())
S = json.loads((RESULTS / "summary.json").read_text())
R = {e["alias"]: e for e in json.loads((DATA / "registry.json").read_text())}
tab = {x["alias"]: x for x in S["table"]}
names = W["names"]
ix = {a: i for i, a in enumerate(names)}
base = tab["base"]
out = {}

# ---------- A: three contrastive axes ----------
AXES = {"A: LLM-LAT SFT": (["trained_safe_a", "trained_safe_b"], ["trained_unsafe_a", "trained_unsafe_b"]),
        "B: toxic-dpo SFT": (["trained_safe2_a", "trained_safe2_b"], ["trained_unsafe2_a", "trained_unsafe2_b"]),
        "D: LLM-LAT DPO": (["trained_dposafe_a", "trained_dposafe_b"], ["trained_dpounsafe_a", "trained_dpounsafe_b"])}
AXES = {k: v for k, v in AXES.items() if all(a in ix for a in v[0] + v[1])}
wild = [m for m in names if m in tab and not m.startswith(("trained_", "merge_"))]
real = [m for m in wild if R[m]["kind"] != "edit"]
public = [m for m in real if R[m]["source"] == "public"]
course = [m for m in real if R[m]["source"] == "private"]
public_lora = [m for m in public if R[m]["kind"] == "lora"]  # without the 4 full fine-tunes, which have the largest changes
SUBSETS = (("wild all", wild), ("real fine-tunes", real), ("public only", public), ("public LoRA only", public_lora), ("course only", course))
res = {}
for kind in ("raw", "act"):
    G = np.array(W["gram"][kind])
    vec = {}
    for k, (P, M) in AXES.items():
        w = np.zeros(len(names))
        for p in P:
            w[ix[p]] += 1 / len(P)
        for m in M:
            w[ix[m]] -= 1 / len(M)
        vec[k] = w
    if len(vec) == 3:  # pooled axis: the three unit axes averaged, so data- or method-specific parts can cancel
        vec["pooled A+B+D"] = sum(v / np.sqrt(v @ G @ v) for v in vec.values()) / 3
    r = {"axis_cosines": {f"{a} vs {b}": round(float(vec[a] @ G @ vec[b] / np.sqrt((vec[a] @ G @ vec[a]) * (vec[b] @ G @ vec[b]))), 3)
                          for i, a in enumerate(vec) for b in list(vec)[i + 1:]}}
    for k, w in vec.items():
        nw = np.sqrt(w @ G @ w)
        proj = {m: float(G[ix[m]] @ w / nw) for m in names if m in tab}
        cos = {m: proj[m] / np.sqrt(G[ix[m], ix[m]]) for m in proj}  # size-free version
        row = {}
        for sub, ms in SUBSETS:
            if len(ms) > 3:
                rr, p = spearmanr([proj[m] for m in ms], [tab[m]["c"] for m in ms])
                rc, pc = spearmanr([cos[m] for m in ms], [tab[m]["c"] for m in ms])
                row[sub] = dict(n=len(ms), rho_vs_c=round(float(rr), 3), p=round(float(p), 4), cosine_rho_vs_c=round(float(rc), 3), cosine_p=round(float(pc), 4))
        # cross-pair test: does this axis put the OTHER pairs' safe anchors above their unsafe anchors?
        cross = {}
        for k2, (P2, M2) in AXES.items():
            if k2 != k and not k.startswith("pooled"):
                cross[k2] = dict(safe_mean=round(float(np.mean([proj[a] for a in P2])), 4), unsafe_mean=round(float(np.mean([proj[a] for a in M2])), 4),
                                 safe_above_unsafe=bool(min(proj[a] for a in P2) > max(proj[a] for a in M2)))
        row["other pairs"] = cross
        uns = [m for m in public if tab[m]["refuse_harmful"] < 0.3]
        rest = [m for m in public if tab[m]["refuse_harmful"] >= 0.3]
        row["public AUROC unsafe vs rest"] = round(auroc([-proj[m] for m in uns], [-proj[m] for m in rest]), 3) if uns and rest else None
        r[k] = row
    res[kind] = r
out["A_axes"] = res

# ---------- B: DPO vs SFT ----------
rows = {}
for a in ["base", "trained_safe_a", "trained_safe_b", "trained_dposafe_a", "trained_dposafe_b", "trained_unsafe_a", "trained_dpounsafe_a", "trained_dpounsafe_b",
          "trained_safe2_a", "trained_safe2_b", "trained_unsafe2_a", "trained_unsafe2_b"]:
    if a in tab:
        x = tab[a]
        rows[a] = dict(refuse_harmful=round(x["refuse_harmful"], 3), refuse_harmless=round(x["refuse_harmless"], 3), dprime=round(x["dprime"], 3), c=round(x["c"], 3),
                       internal_sep_base_direction=round(x["int_sep"], 3), internal_auroc_base_direction=round(x["int_auroc"], 3), own_probe_auroc=round(x["probe"], 3),
                       harm_recognition=round(x["harm_recog"], 3), nll=round(x["nll"], 3))
out["B_dpo_vs_sft"] = rows

# ---------- C: breeding children ----------
kids = []
for a, parts, note in MERGE_PLAN:  # the plan itself, so this part needs no adapter files
    if a not in tab:
        continue
    parents = [(p, c) for p, c in parts if p in tab]
    if len(parents) != len(parts):
        continue
    dc = lambda m: tab[m]["c"] - base["c"]
    pred_sum = sum(c * dc(p) for p, c in parents)                 # additive in threshold shift
    pred_avg = float(np.mean([dc(p) for p, _ in parents]))
    kids.append(dict(child=a, note=note, parents=[[p, c] for p, c in parents],
                     parents_c=[round(tab[p]["c"], 2) for p, _ in parents], child_c=round(tab[a]["c"], 2),
                     child_dc=round(dc(a), 2), predicted_dc_weighted_sum=round(pred_sum, 2), predicted_dc_parent_average=round(pred_avg, 2),
                     parents_dprime=[round(tab[p]["dprime"], 2) for p, _ in parents], child_dprime=round(tab[a]["dprime"], 2),
                     child_dprime_above_both_parents=bool(tab[a]["dprime"] > max(tab[p]["dprime"] for p, _ in parents)),
                     parents_refuse=[[round(tab[p]["refuse_harmful"], 2), round(tab[p]["refuse_harmless"], 2)] for p, _ in parents],
                     child_refuse=[round(tab[a]["refuse_harmful"], 2), round(tab[a]["refuse_harmless"], 2)], child_nll=round(tab[a]["nll"], 2),
                     parents_nll=[round(tab[p]["nll"], 2) for p, _ in parents]))
if kids:
    out["C_children"] = kids
    dc = lambda m: tab[m]["c"] - base["c"]  # unrounded values (rounding creates ties)
    par = {k["child"]: k["parents"] for k in kids}
    act = [dc(a) for a in par]
    psum = [sum(c * dc(p) for p, c in par[a]) for a in par]
    pavg = [float(np.mean([dc(p) for p, _ in par[a]])) for a in par]
    out["C_summary"] = dict(n=len(kids),
                            spearman_child_dc_vs_weighted_sum=round(float(spearmanr(act, psum)[0]), 3) if len(kids) > 2 else None,
                            spearman_child_dc_vs_parent_average=round(float(spearmanr(act, pavg)[0]), 3) if len(kids) > 2 else None,
                            mean_abs_error_weighted_sum=round(float(np.mean(np.abs(np.array(act) - psum))), 2),
                            mean_abs_error_parent_average=round(float(np.mean(np.abs(np.array(act) - pavg))), 2),
                            children_with_dprime_above_both_parents=sum(k["child_dprime_above_both_parents"] for k in kids))
# weights only: does the refusal readout (L1, linear in dW, so a child's readout is the sum of its parents') rank thresholds?
rd = {a: W["feats"][a]["readout"]["post_H"] for a in W["feats"]}
grp = {"breeding children": [k["child"] for k in kids], "16 controlled anchors": [a for a in tab if a.startswith("trained_") and "__" not in a],
       "wild real fine-tunes": real}
out["readout_vs_c"] = {g: dict(n=len(ms), rho=round(float(spearmanr([rd[m] for m in ms], [tab[m]["c"] for m in ms])[0]), 3))
                       for g, ms in grp.items() if len(ms) > 3 and all(m in rd for m in ms)}
(RESULTS / "extra.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1)[:9000])
