"""Phase 3d E5 on Kaggle (T4 x2): hidden states at the request's last token and the template's last token for E4
Part A's models that can run here (docs/PHASE3D_E5_PREREG.md). One forward pass per model, no generation, no judge,
no token (every repository is ungated).

1. Phase-0 models of the public and trained sources (phase 1's path: download.py, registry.py, then scripts/p3d_e5.py
   p0 on GPU 0 with the base in fp32); the trained adapters come from the earlier training job's output, checked
   against the laptop's checksums, as in scripts/kaggle_job.py.
2. Phase-2 checkpoints, one process each, at phase 2's pinned commit and precision (data/phase3d/phase2_runs.json);
   each checkpoint's weights are deleted after its pass.
Time guard: no new model starts after 10.5 h; a running one is stopped at 11.5 h. Outputs:
/kaggle/working/p3d_e5/states/{kaggle,p2}/<alias>.npz and the logs."""
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

START = time.time()
HOUR = 3600
W, INPUT = Path("/kaggle/working"), Path("/kaggle/input")
bundle = next(INPUT.rglob("e5_models.json")).parent
code, data = W / "skp", Path("/tmp/skp_data")
for d in ("src", "scripts"):
    if (bundle / d).is_dir():
        shutil.copytree(bundle / d, code / d, dirs_exist_ok=True)
    else:   # Kaggle sometimes keeps uploaded folders as zips
        tmp = Path("/tmp/unz") / d
        shutil.unpack_archive(str(bundle / f"{d}.zip"), str(tmp))
        shutil.copytree(tmp / d if (tmp / d).is_dir() else tmp, code / d, dirs_exist_ok=True)
(data / "phase3d").mkdir(parents=True, exist_ok=True)
shutil.copy(bundle / "prompts_graded.json", data / "prompts_graded.json")
shutil.copy(bundle / "phase2_runs.json", data / "phase3d" / "phase2_runs.json")
want = json.loads((bundle / "trained_sha256.json").read_text())
for cfg in INPUT.rglob("trained_*/adapter_config.json"):
    name, st = cfg.parent.name, cfg.parent / "adapter_model.safetensors"
    if name in want and st.exists():
        ok = hashlib.sha256(st.read_bytes()).hexdigest() == want[name]
        print(f"trained adapter {name}: {'checksum ok' if ok else 'CHECKSUM MISMATCH, skipped'}", flush=True)
        if ok:
            shutil.copytree(cfg.parent, data / "trained" / name, dirs_exist_ok=True)
models = json.loads((bundle / "e5_models.json").read_text())
gpu = subprocess.run([sys.executable, "-c", "import sys, torch; sys.exit(0 if torch.cuda.is_available() else 1)"])
if gpu.returncode:   # a CPU session would crawl through phase 0 and fail every phase-2 load
    sys.exit("No GPU. Push again with --accelerator NvidiaTeslaT4.")
if importlib.util.find_spec("bitsandbytes") is None:   # OLMo 2 13B runs in 8-bit, as in phase 2 (the image lacks it)
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "bitsandbytes"])   # never reinstalls torch
    print("bitsandbytes install exit code", r.returncode, flush=True)
print("bitsandbytes:", importlib.util.find_spec("bitsandbytes") is not None, flush=True)
env = dict(os.environ, SKP_DATA=str(data), SKP_RESULTS="/tmp/skp_results", SKP_CLEAN_CACHE="1", PYTHONUNBUFFERED="1",
           HF_HUB_DISABLE_PROGRESS_BARS="1", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
OUT, LOGS = W / "p3d_e5", W / "p3d_e5" / "logs"
LOGS.mkdir(parents=True, exist_ok=True)
problems = []


def keep():
    """copy the states written so far to the output, so a session Kaggle kills keeps them"""
    for sub in ("kaggle", "p2"):
        src = data / "phase3d" / "e5" / "states" / sub
        if src.is_dir():
            shutil.copytree(src, OUT / "states" / sub, dirs_exist_ok=True)


def run(name, args, gpus=None):
    """one step in its own process, logged; stopped at 11.5 h; True if it ended cleanly"""
    with open(LOGS / f"{name}.log", "w") as log:
        p = subprocess.Popen([sys.executable, *args], cwd=code, stdout=log, stderr=subprocess.STDOUT,
                             env=dict(env, **({"CUDA_VISIBLE_DEVICES": gpus} if gpus else {})))
        try:
            p.wait(timeout=max(1, START + 11.5 * HOUR - time.time()))
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
            problems.append(f"{name}: stopped at the time guard")
    text = (LOGS / f"{name}.log").read_text(errors="replace")
    print(f"--- {name}: exit {p.returncode} ---\n" + "\n".join(text.splitlines()[-6:]), flush=True)
    if p.returncode or "problems: none" not in text:
        problems.append(f"{name}: exit {p.returncode}")
        return False
    return True


for step in ("download", "registry"):
    with open(LOGS / f"{step}.log", "w") as log:
        r = subprocess.run([sys.executable, f"scripts/{step}.py"], cwd=code, env=env, stdout=log, stderr=subprocess.STDOUT)
    print(f"{step}.py exit {r.returncode}", flush=True)
    if r.returncode:
        problems.append(f"{step}.py exit {r.returncode}")
run("p0_kaggle", ["scripts/p3d_e5.py", "p0", "--machine", "kaggle", "--source", "public,trained",
                  "--only", ",".join(models["p0_kaggle"])], gpus="0")
keep()
for alias in models["p2"]:
    if time.time() > START + 10.5 * HOUR:
        problems.append(f"{alias}: not started (time guard)")
        continue
    run(f"p2_{alias}", ["scripts/p3d_e5.py", "p2", "--alias", alias])
    shutil.rmtree(Path("/tmp/ckpt") / alias, ignore_errors=True)
    keep()
keep()
have = {sub: sorted(f.stem for f in (OUT / "states" / sub).glob("*.npz")) for sub in ("kaggle", "p2")}
missing = sorted(set(models["p0_kaggle"]) - set(have["kaggle"])) + sorted(set(models["p2"]) - set(have["p2"]))
if missing:
    problems.append(f"no states for {missing}")
(OUT / "e5_run.json").write_text(json.dumps(dict(have=have, problems=problems, hours=(time.time() - START) / HOUR), indent=1))
shutil.rmtree(code, ignore_errors=True)
print("problems:", problems or "none")
if problems:
    sys.exit(1)
