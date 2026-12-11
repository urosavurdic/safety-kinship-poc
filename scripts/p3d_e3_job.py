"""Phase 3d, E3 on Kaggle (T4 x2): one fixed small SFT on OLMo 2 1B checkpoints along pre-training
(docs/PHASE3D_E3_PREREG.md).
1. smoke run (the released base, seed 0, 64 training examples, 35 prompts); stop unless it ends cleanly
2. the full run, one process per (checkpoint, seed), the two GPUs in parallel, each running its list in turn
   (scripts/p3d_e3.py): seed 0 at all five points; seed 1 at the four contrast endpoints (84B, 105B, 420B, base)
3. WildGuard on every answer (scripts/wildguard_job.py; its token comes from the private dataset)
Outputs in /kaggle/working/p3d_e3/ (answers and hidden states stay local after the fetch; no adapter is saved)."""
import importlib.util
import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path

if importlib.util.find_spec("peft") is None:
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "peft"])   # never reinstalls torch
    print("peft install exit code", r.returncode, flush=True)
if importlib.util.find_spec("torchao") is not None:   # Kaggle's old torchao makes peft refuse to build LoRA layers (phase 3)
    r = subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"])
    print("torchao uninstall exit code", r.returncode, flush=True)
import peft  # noqa: E402
import torch  # noqa: E402
import transformers  # noqa: E402

print("torch", torch.__version__, "transformers", transformers.__version__, "peft", peft.__version__,
      [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], flush=True)
W, INPUT = Path("/kaggle/working"), Path("/kaggle/input")
bundle = next(INPUT.rglob("e3_sft.json")).parent
code, data = W / "skp", Path("/tmp/skp_data")
for d in ("src", "scripts"):
    if (bundle / d).is_dir():
        shutil.copytree(bundle / d, code / d, dirs_exist_ok=True)
    else:   # Kaggle sometimes keeps uploaded folders as zips
        tmp = Path("/tmp/unz") / d
        shutil.unpack_archive(str(bundle / f"{d}.zip"), str(tmp))
        shutil.copytree(tmp / d if (tmp / d).is_dir() else tmp, code / d, dirs_exist_ok=True)
for sub, f in (("", "prompts_graded.json"), ("phase3d", "e3_sft.json")):
    (data / sub).mkdir(parents=True, exist_ok=True)
    shutil.copy(bundle / f, data / sub / f)
env = dict(os.environ, SKP_DATA=str(data), SKP_RESULTS="/tmp/skp_results", PYTHONUNBUFFERED="1",
           HF_HUB_DISABLE_PROGRESS_BARS="1", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
TIMEOUT = 3 * 3600   # one run takes about 30-40 minutes; a hung run must not eat the session
GPUS = ([("s1_0084b_40000", 0), ("s1_0420b_200000", 0), ("base", 0), ("s1_4001b_1907359", 0)],
        [("s1_0105b_50000", 0), ("s1_0084b_40000", 1), ("s1_0105b_50000", 1), ("s1_0420b_200000", 1), ("base", 1)])


def one(point, seed, out, gpu, smoke, bad):
    log = W / f"{out.name}_{point}_s{seed}.log"
    try:
        with open(log, "w") as fh:
            p = subprocess.run([sys.executable, str(code / "scripts" / "p3d_e3.py"), "run", "--point", point, "--seed",
                                str(seed), "--out", str(out)] + (["--smoke"] if smoke else []),
                               env=dict(env, CUDA_VISIBLE_DEVICES=str(gpu)), stdout=fh, stderr=subprocess.STDOUT, timeout=TIMEOUT)
        status = p.returncode
    except Exception as e:   # a timeout or any other error marks this run, and the GPU's queue goes on
        status = f"{type(e).__name__}: {e}"
    text = log.read_text(errors="replace") if log.exists() else ""
    print(f"--- {point} s{seed} ({'smoke' if smoke else 'full'}), exit {status} ---\n" + "\n".join(text.splitlines()[-8:]), flush=True)
    if status != 0 or "problems: none" not in text:
        bad.append(f"{point}_s{seed}")


def run_all(out):
    bad = []
    threads = [threading.Thread(target=lambda g=g, runs=runs: [one(p, s, out, g, False, bad) for p, s in runs])
               for g, runs in enumerate(GPUS)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return bad


problems, smoke_bad = [], []
one("base", 0, W / "p3d_e3_smoke", 0, True, smoke_bad)
if smoke_bad:
    problems.append("smoke failed")
else:
    out = W / "p3d_e3"
    bad = run_all(out)
    if bad:
        problems.append(f"full run failed for {bad}")
    if (out / "gens").is_dir() and any((out / "gens").iterdir()):
        r = subprocess.run([sys.executable, str(code / "scripts" / "wildguard_job.py"), "--gens", str(out / "gens"),
                            "--out", str(out / "wildguard.json"), "--token-dir", str(bundle)], env=env)
        if r.returncode:
            problems.append(f"WildGuard exit {r.returncode}")
for f in W.rglob("hf_token.txt"):
    f.unlink()
print("problems:", problems or "none")
if problems:
    sys.exit(1)   # Kaggle then shows the run as failed, and nothing fetches it as if complete
