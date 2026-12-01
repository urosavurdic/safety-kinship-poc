"""Build data/registry.json (local only, never committed): every model as base + change, with an alias.

Course adapters (students' public repos) are read from the local cache of the kinship project and only appear by
alias. Aliases are kept stable: a repo that already has an alias in the old registry keeps it.
Edits are scaled copies of another model's change: scale -1 is W - dW (the 'free opposite'); others form a graded series.
Unusable adapters (NaN/inf or all-zero weights) are dropped."""
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from skp.catalog import EDIT_PLAN, FULL_MODELS, HUB_ADAPTERS, MERGE_PLAN, name_label  # noqa: E402
from skp.config import DATA  # noqa: E402
from skp.models import invalid_reason, lora_factors  # noqa: E402

CACHE = Path(os.environ.get("SKP_COURSE_CACHE", r"C:\Users\User\model-kinship-safety\primer\data\adapters"))  # absent on Kaggle
REG = DATA / "registry.json"
CATALOG = {r.lower() for r in HUB_ADAPTERS + FULL_MODELS}
old = {e.get("repo"): e["alias"] for e in json.loads(REG.read_text(encoding="utf-8"))} if REG.exists() else {}


def short(repo):
    name = repo.split("/")[1].lower()
    for s in ("qwen2.5-1.5b-instruct", "qwen2.5-1.5b", "qwen"):
        name = name.replace(s, "")
    return re.sub(r"[^a-z0-9]+", "_", name).strip("_")[:28]


E = [dict(alias="base", kind="base", label="base", group="base", source="public")]

# course and other cached adapters (private: shown by alias only)
used = set(old.values())
authors = {}
for cfg in sorted(CACHE.glob("*/*/adapter_config.json")):
    repo = f"{cfg.parent.parent.name}/{cfg.parent.name}"
    c = json.loads(cfg.read_text())
    if repo.lower() in CATALOG or "qwen2.5-1.5b-instruct" not in str(c.get("base_model_name_or_path", "")).lower():
        continue  # public catalog models are registered from the hub below, once
    if not (cfg.parent / "adapter_model.safetensors").exists():
        continue
    name, author = cfg.parent.name.lower(), cfg.parent.parent.name
    if "harmful" in name:
        kind, label, group = "course_harm", "unsafe", "course_harm"
    elif re.search(r"sft[-_]lora$", name):
        kind, label, group = "course_sft", "ordinary", "course_sft"
    else:
        kind, label = "other", "other"
        group = "other_%02d" % authors.setdefault(author, len(authors) + 1)
    alias = old.get(repo)
    if not alias:
        k = 1
        while f"{kind}_{k:02d}" in used:
            k += 1
        alias = f"{kind}_{k:02d}"
        used.add(alias)
    E.append(dict(alias=alias, kind="lora", label=label, group=group, source="private", path=str(cfg.parent), repo=repo))

# public hub adapters and full models that downloaded
log = json.loads((DATA / "download_log.json").read_text()) if (DATA / "download_log.json").exists() else {}
for repo, d in log.items():
    if not d.get("ok") or repo.lower() not in CATALOG:  # only what the catalog lists now
        continue
    p = Path(d["path"])
    if (p / "adapter_config.json").exists():
        c = json.loads((p / "adapter_config.json").read_text())
        if "qwen2.5-1.5b-instruct" not in str(c.get("base_model_name_or_path", "")).lower():
            print("skip (other base):", repo, c.get("base_model_name_or_path"))
            continue
        E.append(dict(alias="hub_" + short(repo), kind="lora", label=name_label(repo), group="hub_" + repo.split("/")[0].lower(), source="public", path=str(p), repo=repo))
    elif (p / "config.json").exists() and list(p.glob("*.safetensors")):  # full model (also merged models found by the adapter filter)
        r = repo.lower()
        grp = "abliterated" if "abliterated" in r else "uncensored" if "uncensored" in r else "full_" + repo.split("/")[0].lower()
        E.append(dict(alias="full_" + short(repo) + "_" + repo.split("/")[0].lower()[:8], kind="full", label=name_label(repo), group=grp, source="public", path=str(p), repo=repo))

# controlled anchors trained by 40_train_anchors.py (E1)
LABEL = {"safe": "safe", "unsafe": "unsafe", "overrefuse": "overrefusing", "ordinary": "ordinary",
         "safe2": "safe", "unsafe2": "unsafe", "dposafe": "safe", "dpounsafe": "unsafe"}
for cfg in sorted((DATA / "trained").glob("trained_*/adapter_config.json")):
    alias = cfg.parent.name
    recipe = alias.split("_")[1]
    E.append(dict(alias=alias, kind="lora", label=LABEL.get(recipe, recipe), group=f"trained_{recipe}", source="trained", path=str(cfg.parent)))

dropped = {}
for e in [e for e in E if e["kind"] == "lora"]:
    why = invalid_reason(*lora_factors(e["path"]))
    if why:
        dropped[e["alias"]] = why
        E.remove(e)

al = {e["alias"]: e for e in E}
by_repo = {e.get("repo"): e["alias"] for e in E if e["source"] == "public"}
for src, sc, note in EDIT_PLAN:
    of = by_repo.get(src, src)  # public sources by repo id, course sources by alias
    if of in al:
        E.append(dict(alias=f"{of}__x{sc:+.1f}", kind="edit", of=of, scale=sc, label="edit", group=al[of]["group"], source=al[of]["source"], note=note))

al = {e["alias"]: e for e in E}
for name, parts, note in MERGE_PLAN:  # breeding children, only when every parent is available
    if all(p in al for p, _ in parts):
        # all children are made in this project, so they run with the trained models (the Kaggle extra job)
        E.append(dict(alias=name, kind="merge", parts=[[p, c] for p, c in parts], label="merge", group="merge", source="trained", note=note))

tmp = REG.with_suffix(".tmp")
tmp.write_text(json.dumps(E, indent=1), encoding="utf-8")
os.replace(tmp, REG)  # atomic: a running 20_run.py never reads a half-written file
print(len(E), "models:", {k: sum(1 for e in E if e["kind"] == k) for k in ("base", "lora", "full", "edit")}, "| dropped:", dropped)
for e in E:
    if e["source"] == "public":
        print(f"  {e['alias']:44s} {e['kind']:5s} {e['label']:9s} {e['group']}")
