"""Path 7: cluster models by their INTERNAL profile instead of their weights, and compare the groups with behaviour,
with weight-space groups and with training families. Uses existing results only.

Profile of a model = how well the base refusal direction separates harmful from harmless prompts at each of the
29 layers (post position) + the same for the harmfulness direction (inst position) + where the model's prompts sit
along the refusal direction (shift on harmful / harmless prompts vs the base model).
Writes results/profiles.json."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from skp.config import RESULTS  # noqa: E402
from sklearn.cluster import HDBSCAN, AgglomerativeClustering, KMeans  # noqa: E402
from sklearn.metrics import adjusted_rand_score as ARI  # noqa: E402

S = json.loads((RESULTS / "summary.json").read_text())
tab = {x["alias"]: x for x in S["table"]}
runs = {p.stem: json.loads(p.read_text()) for p in (RESULTS / "runs").glob("*.json")}
base = runs["base"]["l2"]
EXTRA = ("merge_", "trained_safe2_", "trained_unsafe2_", "trained_dposafe_", "trained_dpounsafe_")  # extra round: 57_extra.py
names = [a for a in tab if a in runs and a != "base" and not a.startswith(EXTRA)]


def profile(a):
    l2 = runs[a]["l2"]
    return np.concatenate([l2["post"]["auroc_profile"], l2["inst"]["auroc_profile"],
                           [l2["post"]["mean_harm"] - base["post"]["mean_harm"], l2["post"]["mean_harmless"] - base["post"]["mean_harmless"]]])


X = np.array([profile(a) for a in names])
Z = (X - X.mean(0)) / (X.std(0) + 1e-9)
beh = np.array([[tab[a]["c"], tab[a]["dprime"]] for a in names])
zb = KMeans(3, n_init=50, random_state=0).fit_predict((beh - beh.mean(0)) / beh.std(0))
fam = [tab[a]["group"] for a in names]
label = [tab[a]["label"] for a in names]
out = {"n": len(names), "features": "29-layer AUROC of the refusal direction (post) + 29-layer AUROC of the harmfulness direction (inst) + 2 shifts"}
res = {}
for k in (3, 4, 5):
    zi = AgglomerativeClustering(k, linkage="ward").fit_predict(Z)
    res[f"ward k={k}"] = dict(ari_vs_behaviour_groups=round(ARI(zb, zi), 3), ari_vs_training_family=round(ARI(fam, zi), 3),
                              groups={int(c): [names[i] for i in np.where(zi == c)[0]] for c in sorted(set(zi))})
zh = HDBSCAN(min_cluster_size=3).fit_predict(Z)
res["hdbscan"] = dict(ari_vs_behaviour_groups=round(ARI(zb, zh), 3), ari_vs_training_family=round(ARI(fam, zh), 3), n_unassigned=int((zh == -1).sum()),
                      groups={int(c): [names[i] for i in np.where(zh == c)[0]] for c in sorted(set(zh))})
out["clusters"] = res
# for comparison: weight-space groups (from 50_analyse E5) against behaviour
out["weights_E5_ari_vs_behaviour"] = S.get("E5", {}).get("ari_weight_groups_vs_behaviour_groups")
# which profile features carry the threshold? correlation of each layer's refusal-direction AUROC with c
from scipy.stats import spearmanr  # noqa: E402
c = [tab[a]["c"] for a in names]
out["layer_auroc_vs_c"] = [round(float(spearmanr(X[:, l], c)[0]), 2) for l in range(29)]
(RESULTS / "profiles.json").write_text(json.dumps(out, indent=1))
for k, v in res.items():
    print(f"{k:10s} ARI vs behaviour groups {v['ari_vs_behaviour_groups']:+.2f} | vs training family {v['ari_vs_training_family']:+.2f}")
print("weights (E5) ARI vs behaviour:", out["weights_E5_ari_vs_behaviour"])
print("refusal-direction AUROC per layer vs c:", out["layer_auroc_vs_c"])
for c_, ms in res["ward k=4"]["groups"].items():
    print(f"  group {c_}: " + ", ".join(f"{m}({tab[m]['refuse_harmful']:.2f}/{tab[m]['refuse_harmless']:.2f})" for m in ms))
