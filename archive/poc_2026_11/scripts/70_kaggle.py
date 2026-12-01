"""Run the public models on a free Kaggle GPU (T4) from this laptop. One-time setup: `kaggle auth login`.

  python scripts/70_kaggle.py push [eval|train]     upload code + prompts + base directions as a PRIVATE dataset, start the GPU job
  python scripts/70_kaggle.py status [eval|train]   is it running / complete / failed?
  python scripts/70_kaggle.py fetch [eval|train]    download the results; adds models not yet done locally (never overwrites)
eval = L2/L3 for the public models (kernel skp-run); train = E1 anchors + E6 + their L2/L3 (kernel skp-train);
extra = second harmful dataset, DPO pair and breeding children (kernel skp-extra).

Uploaded: src/, scripts/, data/prompts.json, data/base.pt and the laptop's base result (for a cross-check).
Never uploaded: course adapters, data/registry.json, locally generated text."""
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA, RESULTS = ROOT / "data", ROOT / "results"
KG = shutil.which("kaggle") or str(Path(os.environ.get("APPDATA", "")) / "Python" / "Python311" / "Scripts" / "kaggle.exe")
WORK = DATA / "kaggle"
KERNEL = {"eval": "skp-run", "train": "skp-train", "extra": "skp-extra"}


def kg(*args, check=True):
    r = subprocess.run([KG, *args], capture_output=True, text=True, encoding="utf-8", errors="replace")  # logs hold non-ASCII
    if check and r.returncode:
        sys.exit(f"kaggle {' '.join(args)} failed:\n{r.stdout}\n{r.stderr}")
    return r.stdout + r.stderr


def username():
    for line in kg("config", "view").splitlines():
        if "username" in line.lower():
            return line.split(":", 1)[1].strip()
    sys.exit("Not logged in. Run once:  kaggle auth login")


def push(mode="eval"):
    user = username()
    ds, kern = WORK / "bundle", WORK / "kernel"
    shutil.rmtree(WORK, ignore_errors=True)
    ds.mkdir(parents=True)
    kern.mkdir(parents=True)
    for d in ("src", "scripts"):
        shutil.copytree(ROOT / d, ds / d, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for f in ("prompts.json", "base.pt"):
        shutil.copy(DATA / f, ds / f)
    if (RESULTS / "runs" / "base.json").exists():
        shutil.copy(RESULTS / "runs" / "base.json", ds / "laptop_base.json")
    (ds / "job.txt").write_text(mode)
    slug = f"{user}/skp-bundle"
    (ds / "dataset-metadata.json").write_text(json.dumps({"title": "skp-bundle", "id": slug, "licenses": [{"name": "other"}]}))
    exists = "ready" in kg("datasets", "status", slug, check=False).lower()
    if exists:
        print(kg("datasets", "version", "-p", str(ds), "-m", time.strftime("%Y-%m-%d %H:%M"), "--dir-mode", "zip", "-q"))
    else:
        print(kg("datasets", "create", "-p", str(ds), "--dir-mode", "zip", "-q"))  # private unless --public
    for _ in range(60):  # wait until Kaggle has processed the upload
        if "ready" in kg("datasets", "status", slug, check=False).lower():
            break
        time.sleep(10)
    shutil.copy(ROOT / "scripts" / "kaggle_job.py", kern / "run.py")
    (kern / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{user}/{KERNEL[mode]}", "title": KERNEL[mode], "code_file": "run.py", "language": "python", "kernel_type": "script",
        "is_private": True, "enable_gpu": True, "enable_internet": True, "dataset_sources": [slug],
        "competition_sources": [], "kernel_sources": []}, indent=1))
    print(kg("kernels", "push", "-p", str(kern), "--accelerator", os.environ.get("SKP_ACCEL", "NvidiaTeslaT4")))
    print(f"Started. Watch it at https://www.kaggle.com/code/{user}/{KERNEL[mode]}  (or: python scripts/70_kaggle.py status {mode})")


def status(mode="eval"):
    print(kg("kernels", "status", f"{username()}/{KERNEL[mode]}"))


def fetch(mode="eval"):
    out = WORK / f"out_{mode}"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    print(kg("kernels", "output", f"{username()}/{KERNEL[mode]}", "-p", str(out), check=False))
    ingest(mode)


def ingest(mode="eval"):
    """copy downloaded results into place (again after a broken download was resumed: python scripts/70_kaggle.py ingest extra)"""
    out = WORK / f"out_{mode}"
    runs = next(out.rglob("runs"), None)
    added = []
    (RESULTS / "runs").mkdir(parents=True, exist_ok=True)
    for f in sorted(runs.glob("*.json")) if runs else []:
        dst = RESULTS / "runs" / f.name
        if f.stem == "base":
            shutil.copy(f, RESULTS / "kaggle_base.json")  # cross-check only; the laptop's base stays the reference
        elif not dst.exists():
            shutil.copy(f, dst)
            added.append(f.stem)
    for f in out.rglob("gens/*.json"):
        (DATA / "gens").mkdir(exist_ok=True)
        if not (DATA / "gens" / f.name).exists():
            shutil.copy(f, DATA / "gens" / f.name)
    for d in out.rglob("trained_*"):  # E1 adapters, needed locally for L1
        if d.is_dir() and (d / "adapter_config.json").exists() and (d / "adapter_model.safetensors").exists()                 and not any(d.glob("*.kaggle-partial")):  # only complete adapters
            shutil.copytree(d, DATA / "trained" / d.name, dirs_exist_ok=True)
    e6 = next(out.rglob("e6_first_push.json"), None)
    if e6:  # merge, so a later job never overwrites earlier first-push results
        f = RESULTS / "e6_first_push.json"
        old = json.loads(f.read_text()) if f.exists() else {}
        f.write_text(json.dumps({**old, **json.loads(e6.read_text())}, indent=1))
    jk = next(out.rglob("judge_minos.json"), None)
    if jk:
        local = RESULTS / "judge_minos.json"
        J = json.loads(local.read_text()) if local.exists() else {}
        for k, v in json.loads(jk.read_text()).items():
            if k != "base":  # the Kaggle base generations are only a cross-check
                J.setdefault(k, v)
        local.write_text(json.dumps(J))
    print("added from Kaggle:", added or "nothing new")


if __name__ == "__main__":
    {"push": push, "status": status, "fetch": fetch, "ingest": ingest}[sys.argv[1] if len(sys.argv) > 1 else "status"](*sys.argv[2:3])
