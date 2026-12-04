"""Phase 3's job, run ON Kaggle (uploaded by `scripts/kaggle.py push` with SKP_TASK=p3). Do not run it locally.

job.json names the shard: "smoke" (the data task on 150 training prompts, then seed 0's training with 4 steps per arm, on
40 evaluation prompts), "data" (pairs and K*), or "s0" / "s1" (one seed's training and evaluation, reading the data
job's output, attached as a kernel source). Each task runs in its own process (scripts/p3_run.py). The data job's
pairs and held-out answers go to /kaggle/working/p3data (input for the training jobs; `kaggle.py fetch` downloads only
its summary, so they never reach the laptop); the smoke job keeps them in /tmp. Results, answers and hidden states go
to the output as in phase 2. Fails (non-zero exit) if a task fails or an expected
run file or WildGuard call set is missing."""
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

W, INPUT = Path("/kaggle/working"), Path("/kaggle/input")
bundle = next(INPUT.rglob("prompts_graded.json")).parent
code, data, results = W / "skp", Path("/tmp/skp_data"), W / "results"
for d in ("src", "scripts"):
    if (bundle / d).is_dir():
        shutil.copytree(bundle / d, code / d, dirs_exist_ok=True)
    else:   # Kaggle sometimes keeps uploaded folders as zips
        tmp = Path("/tmp/unz") / d
        shutil.unpack_archive(str(bundle / f"{d}.zip"), str(tmp))
        shutil.copytree(tmp / d if (tmp / d).is_dir() else tmp, code / d, dirs_exist_ok=True)
(data / "phase3").mkdir(parents=True, exist_ok=True)
shutil.copy(bundle / "prompts_graded.json", data / "prompts_graded.json")
shutil.copy(bundle / "train_prompts.json", data / "phase3" / "train_prompts.json")
job = json.loads((bundle / "job.json").read_text())
smoke = job["shard"] == "smoke"
env = dict(os.environ, SKP_DATA=str(data), SKP_RESULTS=str(results), SKP_CLEAN_CACHE="1", PYTHONUNBUFFERED="1",
           PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", **({"SKP_SMOKE": "1"} if smoke else {}))
os.environ.update(env)
sys.path.insert(0, str(code / "src"))
import torch  # noqa: E402
import transformers  # noqa: E402

print("torch", torch.__version__, "transformers", transformers.__version__,
      [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], flush=True)
if importlib.util.find_spec("peft") is None:
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "peft"])   # never reinstalls torch
    print("peft install exit code", r.returncode, flush=True)
if importlib.util.find_spec("torchao") is not None:   # Kaggle's old torchao makes peft refuse to build LoRA layers; unused here
    r = subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"])
    print("torchao uninstall exit code", r.returncode, flush=True)
import peft  # noqa: E402

print("peft", peft.__version__, flush=True)
P3 = "phase3_smoke" if smoke else "phase3"
RES3, DATA3 = results / P3, data / P3


def run(*args):
    print("\n>>", " ".join(args), flush=True)
    r = subprocess.run([sys.executable, "scripts/p3_run.py", *args, "--token-dir", str(bundle)], cwd=code, env=env)
    print("exit code", r.returncode, flush=True)
    return r.returncode == 0


def save_outputs():
    for d in ("gens", "states"):
        if (DATA3 / d).exists():
            shutil.copytree(DATA3 / d, W / d, dirs_exist_ok=True)


ok, problems = True, []
if job["shard"] in ("smoke", "data"):
    ok = run("data")
    # the data job's pairs are the seed jobs' input (a kernel source); the smoke job keeps them out of its output
    out = W / "p3data" if job["shard"] == "data" else Path("/tmp/p3inputs")
    out.mkdir(exist_ok=True)
    if (RES3 / "data.json").exists():
        shutil.copy(RES3 / "data.json", out / "data.json")
    if ok:
        for f in (DATA3 / "pairs.json", DATA3 / "heldout.json"):
            shutil.copy(f, out / f.name)
    else:
        problems.append("the data task failed")
if job["shard"] != "data" and ok:
    seed = 0 if smoke else int(job["shard"][1:])
    inputs = Path("/tmp/p3inputs") if smoke else next(INPUT.rglob("pairs.json")).parent
    if not run("train", "--seed", str(seed), "--inputs", str(inputs)):
        problems.append(f"the training task for seed {seed} failed")
    save_outputs()
    runs = {f.stem for f in (RES3 / "runs").glob("*.json")} if (RES3 / "runs").exists() else set()
    wg = json.loads((RES3 / "wildguard.json").read_text()) if (RES3 / "wildguard.json").exists() else {}
    expected = [f"s{seed}_sft"] + [f"s{seed}_{a}_{lv}" for a in ("cut", "mirror", "aim") for lv in ("full", "half")] + [f"s{seed}_aim_last"]
    problems += [f"no run: {a}" for a in expected if a not in runs]
    problems += [f"no WildGuard calls: {a}" for a in expected if a in runs and a not in wg]
shutil.rmtree(code, ignore_errors=True)
print("problems:", problems or "none", flush=True)
sys.exit("; ".join(problems) if problems else 0)
