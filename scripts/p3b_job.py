"""Phase 3b's job, run ON Kaggle (uploaded by `scripts/kaggle.py push` with SKP_TASK=p3b). Do not run it locally.

job.json names the shard:
- "pilot": the learning-rate pilot (aim on seed 0 at each candidate rate; recipes r1, r2 on one GPU and r3, r4 on the
  other), then a smoke run of the whole pipeline (both seeds, every recipe, a few steps per arm, 40 evaluation prompts,
  WildGuard).
- "r1" ... "r4": one recipe, seed 0 on one GPU and seed 1 on the other at the same time, then WildGuard on both seeds'
  answers ("r1" also evaluates the SFT baseline of each seed).
Every shard reads the phase-3 data job's pairs, attached as a kernel source; they never reach the output. Fails
(non-zero exit) if a process fails or an expected run file or WildGuard call set is missing."""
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
data.mkdir(parents=True, exist_ok=True)
shutil.copy(bundle / "prompts_graded.json", data / "prompts_graded.json")
shard = json.loads((bundle / "job.json").read_text())["shard"]
base_env = dict(os.environ, SKP_DATA=str(data), SKP_RESULTS=str(results), SKP_CLEAN_CACHE="1", PYTHONUNBUFFERED="1",
                PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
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
assert torch.cuda.device_count() >= 2, "phase 3b runs one process per GPU: choose the T4 x2 accelerator"
inputs = next(INPUT.rglob("pairs.json")).parent


def parallel(jobs, smoke=False):
    """run each argument list as its own process on its own GPU, at the same time; True if all succeed"""
    env = dict(base_env, **({"SKP_SMOKE": "1"} if smoke else {}))
    procs = []
    for gpu, args in enumerate(jobs):
        cmd = [sys.executable, "scripts/p3b_run.py", *args, "--inputs", str(inputs)]
        print(f"\n>> GPU {gpu}:", " ".join(cmd), flush=True)
        procs.append(subprocess.Popen(cmd, cwd=code, env=dict(env, CUDA_VISIBLE_DEVICES=str(gpu))))
    codes = [p.wait() for p in procs]
    print("exit codes", codes, flush=True)
    return all(c == 0 for c in codes)


def judge(smoke=False):
    env = dict(base_env, **({"SKP_SMOKE": "1"} if smoke else {}))
    cmd = [sys.executable, "scripts/p3b_run.py", "judge", "--token-dir", str(bundle)]
    print("\n>>", " ".join(cmd), flush=True)
    return subprocess.run(cmd, cwd=code, env=env).returncode == 0


def check(name, seeds, recipes, baseline):
    """every pick a training run made (a target with no checkpoint in band is "not measurable" and has none) has a run
    file and WildGuard calls; so does each seed's baseline"""
    res = results / name
    runs = {f.stem for f in (res / "runs").glob("*.json")} if (res / "runs").exists() else set()
    wg = json.loads((res / "wildguard.json").read_text()) if (res / "wildguard.json").exists() else {}
    expected, problems = [f"s{s}_sft" for s in seeds if baseline], []
    for s in seeds:
        for r in recipes:
            f = res / f"training_s{s}_{r}.json"
            if not f.exists():
                problems.append(f"no training record: seed {s}, {r}")
                continue
            picks = json.loads(f.read_text())["picks"]
            expected += [f"s{s}_{r}_{a}_{lv}" for a, levels in picks.items() for lv, c in levels.items() if c is not None]
    return problems + [f"no run: {a}" for a in expected if a not in runs] +         [f"no WildGuard calls: {a}" for a in expected if a in runs and a not in wg]


problems = []
if shard == "pilot":
    if not parallel([["pilot", "--recipes", "r1,r2"], ["pilot", "--recipes", "r3,r4"]]):
        problems.append("the learning-rate pilot failed")
    if not parallel([["run", "--seed", "0", "--baseline"], ["run", "--seed", "1", "--baseline"]], smoke=True):
        problems.append("the smoke run failed")
    elif not judge(smoke=True):
        problems.append("WildGuard failed in the smoke run")
    problems += check("phase3b_smoke", (0, 1), ("r1", "r2", "r3", "r4"), True)
    problems += [f"no pilot for {r}" for r in ("r1", "r2", "r3", "r4") if not (results / "phase3b" / f"pilot_{r}.json").exists()]
else:
    base = ["--baseline"] if shard == "r1" else []
    if not parallel([["run", "--seed", "0", "--recipes", shard, *base], ["run", "--seed", "1", "--recipes", shard, *base]]):
        problems.append(f"a training process of {shard} failed")
    if not judge():
        problems.append("WildGuard failed")
    problems += check("phase3b", (0, 1), (shard,), shard == "r1")
for name in ("phase3b", "phase3b_smoke"):
    for d in ("gens", "states"):
        if (data / name / d).exists():
            shutil.copytree(data / name / d, W / name / d, dirs_exist_ok=True)
shutil.rmtree(code, ignore_errors=True)
print("problems:", problems or "none", flush=True)
sys.exit("; ".join(problems) if problems else 0)
