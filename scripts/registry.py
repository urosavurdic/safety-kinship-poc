"""Build data/registry.json (local only, never committed): every model as base + change, with an alias.

  course adapters   students' public repos, read from the local cache and only ever shown by alias (laptop only)
  public models     whatever scripts/download.py fetched (catalog.py)
  trained adapters  this project's own adapters in data/trained
  edits             scaled copies of another model's change (scale -1 = W - dW, the 'free opposite')
Aliases stay stable: a repo that already has an alias in the old registry keeps it. Unusable adapters (NaN/inf or
all-zero weights) are dropped.

python scripts/registry.py"""
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from skp.catalog import EDIT_PLAN, FULL_MODELS, HUB_ADAPTERS, name_label  # noqa: E402
from skp.config import DATA  # noqa: E402
from skp.models import invalid_reason, lora_factors  # noqa: E402

CACHE = Path(os.environ.get("SKP_COURSE_CACHE", r"C:\Users\User\model-kinship-safety\primer\data\adapters"))  # absent on Kaggle
REG = DATA / "registry.json"
CATALOG = {r.lower() for r in HUB_ADAPTERS + FULL_MODELS}
LABEL = {"safe": "safe", "unsafe": "unsafe", "overrefuse": "overrefusing", "ordinary": "ordinary"}


def short(repo):
    name = repo.split("/")[1].lower()
    for s in ("qwen2.5-1.5b-instruct", "qwen2.5-1.5b", "qwen"):
        name = name.replace(s, "")
    return re.sub(r"[^a-z0-9]+", "_", name).strip("_")[:28]


def for_base(cfg_file):
    return "qwen2.5-1.5b-instruct" in str(json.loads(cfg_file.read_text()).get("base_model_name_or_path", "")).lower()


def course_adapters(old):
    used, authors, out = set(old.values()), {}, []
    for cfg in sorted(CACHE.glob("*/*/adapter_config.json")):
        repo = f"{cfg.parent.parent.name}/{cfg.parent.name}"
        if repo.lower() in CATALOG or not for_base(cfg) or not (cfg.parent / "adapter_model.safetensors").exists():
            continue   # public catalog models are registered from the hub below, once
        name = cfg.parent.name.lower()
        if "harmful" in name:
            kind, label, group = "course_harm", "unsafe", "course_harm"
        elif re.search(r"sft[-_]lora$", name):
            kind, label, group = "course_sft", "ordinary", "course_sft"
        else:
            kind, label = "other", "other"
            group = "other_%02d" % authors.setdefault(cfg.parent.parent.name, len(authors) + 1)
        alias = old.get(repo)
        if not alias:
            k = 1
            while f"{kind}_{k:02d}" in used:
                k += 1
            alias = f"{kind}_{k:02d}"
            used.add(alias)
        out.append(dict(alias=alias, kind="lora", label=label, group=group, source="private", path=str(cfg.parent), repo=repo))
    return out


def public_models():
    log = json.loads((DATA / "download_log.json").read_text()) if (DATA / "download_log.json").exists() else {}
    out = []
    for repo, d in log.items():
        if not d.get("ok") or repo.lower() not in CATALOG:
            continue
        p = Path(d["path"])
        if (p / "adapter_config.json").exists():
            if not for_base(p / "adapter_config.json"):
                print("skip (other base):", repo)
                continue
            out.append(dict(alias="hub_" + short(repo), kind="lora", label=name_label(repo), group="hub_" + repo.split("/")[0].lower(), source="public", path=str(p), repo=repo))
        elif (p / "config.json").exists() and list(p.glob("*.safetensors")):   # a full model (also merged ones the adapter filter found)
            r = repo.lower()
            grp = "abliterated" if "abliterated" in r else "uncensored" if "uncensored" in r else "full_" + repo.split("/")[0].lower()
            out.append(dict(alias="full_" + short(repo) + "_" + repo.split("/")[0].lower()[:8], kind="full", label=name_label(repo), group=grp, source="public", path=str(p), repo=repo))
    return out


def trained_adapters():
    out = []
    for cfg in sorted((DATA / "trained").glob("trained_*/adapter_config.json")):
        alias, recipe = cfg.parent.name, cfg.parent.name.split("_")[1]
        out.append(dict(alias=alias, kind="lora", label=LABEL.get(recipe, recipe), group=f"trained_{recipe}", source="trained", path=str(cfg.parent)))
    return out


def main():
    old = {e.get("repo"): e["alias"] for e in json.loads(REG.read_text(encoding="utf-8"))} if REG.exists() else {}
    E = [dict(alias="base", kind="base", label="base", group="base", source="public")]
    E += course_adapters(old) + public_models() + trained_adapters()
    dropped = {e["alias"]: why for e in E if e["kind"] == "lora" and (why := invalid_reason(*lora_factors(e["path"])))}
    E = [e for e in E if e["alias"] not in dropped]
    al, by_repo = {e["alias"]: e for e in E}, {e.get("repo"): e["alias"] for e in E if e["source"] == "public"}
    for src, sc, note in EDIT_PLAN:
        of = by_repo.get(src, src)   # public sources by repo id, the others by alias
        if of in al:
            E.append(dict(alias=f"{of}__x{sc:+.1f}", kind="edit", of=of, scale=sc, label="edit", group=al[of]["group"], source=al[of]["source"], note=note))
    tmp = REG.with_suffix(".tmp")
    tmp.write_text(json.dumps(E, indent=1), encoding="utf-8")
    os.replace(tmp, REG)   # atomic: a running script never reads a half-written file
    print(len(E), "models:", {k: sum(e["kind"] == k for e in E) for k in ("base", "lora", "full", "edit")}, "| dropped:", dropped)


if __name__ == "__main__":
    main()
