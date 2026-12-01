"""Run the Kaggle half of phase 0 on a free T4 GPU, from this laptop. One-time setup: `kaggle auth login`.

  python scripts/kaggle.py push [--smoke]   upload code + prompt set as a PRIVATE dataset and start the job
  python scripts/kaggle.py status [--smoke] running / complete / error
  python scripts/kaggle.py fetch [--smoke]  download the job's output (rerun if it breaks: it resumes) and copy it into place

Uploaded: src/, scripts/, data/prompts_graded.json and the checksums of this project's trained adapters. The adapters
themselves are not uploaded: the job reads them from the earlier training job's output on Kaggle (skp-train) and
checks them against these checksums. Never uploaded: course adapters, data/registry.json, generated text."""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from skp.config import DATA, OUT  # noqa: E402

KG = shutil.which("kaggle") or str(Path(os.environ.get("APPDATA", "")) / "Python" / "Python311" / "Scripts" / "kaggle.exe")
WORK = DATA / "kaggle"
TRAIN_KERNEL = "skp-train"   # earlier job whose output holds the first-round trained adapters


def kg(*args, check=True):
    r = subprocess.run([KG, *args], capture_output=True, text=True, encoding="utf-8", errors="replace")   # logs hold non-ASCII
    if check and r.returncode:
        sys.exit(f"kaggle {' '.join(args)} failed:\n{r.stdout}\n{r.stderr}")
    return (r.stdout or "") + (r.stderr or "")


def username():
    for line in kg("config", "view").splitlines():
        if "username" in line.lower():
            return line.split(":", 1)[1].strip()
    sys.exit("Not logged in. Run once:  kaggle auth login")


def kernel(smoke):
    return "skp-phase0-smoke" if smoke else "skp-phase0"


def sha256(f):
    h = hashlib.sha256()
    with open(f, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def push(smoke):
    user = username()
    ds, kern = WORK / "bundle", WORK / "kernel"
    shutil.rmtree(WORK / "bundle", ignore_errors=True)
    shutil.rmtree(WORK / "kernel", ignore_errors=True)
    ds.mkdir(parents=True)
    kern.mkdir(parents=True)
    for d in ("src", "scripts"):
        shutil.copytree(ROOT / d, ds / d, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    shutil.copy(DATA / "prompts_graded.json", ds / "prompts_graded.json")
    hashes = {f.parent.name: sha256(f) for f in sorted((DATA / "trained").glob("trained_*/adapter_model.safetensors"))}
    (ds / "trained_sha256.json").write_text(json.dumps(hashes, indent=1))
    (ds / "job.json").write_text(json.dumps(dict(smoke=smoke)))
    slug = f"{user}/skp-bundle"
    (ds / "dataset-metadata.json").write_text(json.dumps({"title": "skp-bundle", "id": slug, "licenses": [{"name": "other"}]}))
    if "ready" in kg("datasets", "status", slug, check=False).lower():
        print(kg("datasets", "version", "-p", str(ds), "-m", time.strftime("%Y-%m-%d %H:%M"), "--dir-mode", "zip", "-q"))
    else:
        print(kg("datasets", "create", "-p", str(ds), "--dir-mode", "zip", "-q"))   # private unless --public
    for _ in range(60):   # wait until Kaggle has processed the upload
        if "ready" in kg("datasets", "status", slug, check=False).lower():
            break
        time.sleep(10)
    shutil.copy(ROOT / "scripts" / "kaggle_job.py", kern / "run.py")
    (kern / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{user}/{kernel(smoke)}", "title": kernel(smoke), "code_file": "run.py", "language": "python", "kernel_type": "script",
        "is_private": True, "enable_gpu": True, "enable_internet": True, "dataset_sources": [slug],
        "kernel_sources": [f"{user}/{TRAIN_KERNEL}"], "competition_sources": []}, indent=1))
    print(kg("kernels", "push", "-p", str(kern), "--accelerator", os.environ.get("SKP_ACCEL", "NvidiaTeslaT4")))
    print(f"Started: https://www.kaggle.com/code/{user}/{kernel(smoke)}")


def status(smoke):
    print(kg("kernels", "status", f"{username()}/{kernel(smoke)}"))


def fetch(smoke):
    out = WORK / f"out_{kernel(smoke)}"
    out.mkdir(parents=True, exist_ok=True)
    print(kg("kernels", "output", f"{username()}/{kernel(smoke)}", "-p", str(out), check=False))
    if any(out.rglob("*.kaggle-partial")):
        sys.exit("Download incomplete: run fetch again (it resumes).")
    dest = OUT if not smoke else OUT.parent / "phase0_smoke"
    src = next(out.rglob("phase0"), None)
    if src:
        shutil.copytree(src, dest, dirs_exist_ok=True)   # harm scores, runs/kaggle, minos/kaggle, the job log
    for g in out.rglob("gens/kaggle"):
        shutil.copytree(g, DATA / ("phase0_smoke" if smoke else "phase0") / "gens" / "kaggle", dirs_exist_ok=True)
    print("copied into", dest)


if __name__ == "__main__":
    cmd, smoke = (sys.argv[1] if len(sys.argv) > 1 else "status"), "--smoke" in sys.argv
    {"push": push, "status": status, "fetch": fetch}[cmd](smoke)
