"""The job that runs ON Kaggle (uploaded by scripts/kaggle.py as the kernel's script). Do not run it locally.

job.json picks what it does:
- phase 0 (default): harm ratings first, one process per rater (each 7B rater needs both GPUs), then the public models
  are downloaded, then answers and the inside measure for base + public + trained models, then the second judge;
- max_new != 32: the same models' longer answers and the second judge only;
- task "inside" (phase 1): the hidden states of base + public + trained models only (scripts/inside.py).
Every step writes its own output, so a stopped run still leaves everything finished so far. Kaggle's own
torch/transformers are used; nothing is installed."""
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

W, INPUT = Path("/kaggle/working"), Path("/kaggle/input")
bundle = next(INPUT.rglob("prompts_graded.json")).parent   # wherever Kaggle mounted the dataset
code, data, results = W / "skp", Path("/tmp/skp_data"), W / "results"
for d in ("src", "scripts"):
    if (bundle / d).is_dir():   # Kaggle usually unpacks uploaded folders
        shutil.copytree(bundle / d, code / d, dirs_exist_ok=True)
    else:                       # otherwise it is a zip, with or without the folder name inside
        tmp = Path("/tmp/unz") / d
        shutil.unpack_archive(str(bundle / f"{d}.zip"), str(tmp))
        shutil.copytree(tmp / d if (tmp / d).is_dir() else tmp, code / d, dirs_exist_ok=True)
data.mkdir(parents=True, exist_ok=True)
shutil.copy(bundle / "prompts_graded.json", data / "prompts_graded.json")
job = json.loads((bundle / "job.json").read_text())
smoke, max_new = job["smoke"], job.get("max_new", 32)   # max_new != 32: the longer-answer check (answers + Minos only)

import torch  # noqa: E402
import transformers  # noqa: E402

print("torch", torch.__version__, "transformers", transformers.__version__, "| smoke run" if smoke else "", flush=True)
assert torch.cuda.is_available(), "No GPU. Push again with --accelerator NvidiaTeslaT4."
print("GPUs:", [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], flush=True)

# this project's trained adapters, from the earlier training job's output, checked against the laptop's checksums
want = json.loads((bundle / "trained_sha256.json").read_text())
for cfg in INPUT.rglob("trained_*/adapter_config.json"):
    name, st = cfg.parent.name, cfg.parent / "adapter_model.safetensors"
    if name in want and st.exists():
        ok = hashlib.sha256(st.read_bytes()).hexdigest() == want[name]
        print(f"trained adapter {name}: {'checksum ok' if ok else 'CHECKSUM MISMATCH, skipped'}", flush=True)
        if ok:
            shutil.copytree(cfg.parent, data / "trained" / name, dirs_exist_ok=True)

env = dict(os.environ, SKP_DATA=str(data), SKP_RESULTS=str(results), SKP_CLEAN_CACHE="1", PYTHONUNBUFFERED="1",
           PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", SKP_MAX_NEW=str(max_new),
           **({"SKP_SMOKE": "1"} if smoke else {}))


def run(*args):
    print("\n>>", " ".join(args), flush=True)
    r = subprocess.run([sys.executable, *args], cwd=code, env=env)
    print("exit code", r.returncode, flush=True)
    return r.returncode == 0


sys.path.insert(0, str(code / "src"))
os.environ.update(env)
from skp.config import VARIANT  # noqa: E402
from skp.rating import RATERS  # noqa: E402

if job.get("task") == "inside":   # phase 1: hidden states only (scripts/inside.py), no answers, raters or judges
    from skp.config import STATES  # noqa: E402
    run("scripts/download.py")
    run("scripts/registry.py")
    run("scripts/inside.py", "--machine", "kaggle", "--source", "public,trained")
    files = sorted((STATES / "kaggle").glob("*.npz"))
    (W / "states" / "kaggle").mkdir(parents=True, exist_ok=True)
    for f in files:
        shutil.copy(f, W / "states" / "kaggle" / f.name)
    shutil.rmtree(code, ignore_errors=True)
    print(f"{len(files)} state files in the output", flush=True)
    sys.exit(0 if files else "no state files were written: the run failed")

if max_new == 32:
    for rater in RATERS:   # one process per rater: a 7B model does not fully leave the GPUs inside one process
        if not run("scripts/rate.py", "--rater", rater):
            run("scripts/rate.py", "--rater", rater)   # one retry (e.g. a broken download); the analysis flags a missing rater
run("scripts/download.py")
run("scripts/registry.py")
if max_new == 32:
    run("scripts/run.py", "--machine", "kaggle", "--source", "public,trained", "--inside", "--samples", "2" if smoke else "4")
else:   # longer answers only, one process per GPU on half of the models each (the harm scores and the probe exist)
    n = max(torch.cuda.device_count(), 1)
    procs = [subprocess.Popen([sys.executable, "scripts/run.py", "--machine", "kaggle", "--source", "public,trained",
                               "--shard", f"{i}/{n}"], cwd=code, env=dict(env, CUDA_VISIBLE_DEVICES=str(i)))
             for i in range(n)]
    print("shard exit codes", [p.wait() for p in procs], flush=True)
run("scripts/judge.py", "--machine", "kaggle")
gens = data / VARIANT / "gens" / "kaggle"
if gens.exists():
    shutil.copytree(gens, W / "gens" / "kaggle", dirs_exist_ok=True)
shutil.rmtree(code, ignore_errors=True)   # keep the output to results only
