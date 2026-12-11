"""Phase 3d, E2 on Kaggle (T4 x2): phase 2's stage models on PluriHarms (docs/PHASE3D_E2_PREREG.md).
1. smoke run (8 prompts) of Qwen2.5-1.5B-Instruct and OLMo 2 1B SFT (the converted-checkpoint path); stop unless clean
2. the full run, one process per model (a crash loses only that model), 7-8B models split over both GPUs (scripts/p3d_e2.py)
3. WildGuard on every answer, with PluriHarms' prompts (scripts/wildguard_job.py; its token comes from the private dataset)
Outputs in /kaggle/working/p3d_e2/ (answers stay local after the fetch)."""
import os
import shutil
import subprocess
import sys
from pathlib import Path

W, INPUT = Path("/kaggle/working"), Path("/kaggle/input")
bundle = next(INPUT.rglob("pluriharms_prompts.json")).parent
code, data = W / "skp", Path("/tmp/skp_data")
for d in ("src", "scripts"):
    if (bundle / d).is_dir():
        shutil.copytree(bundle / d, code / d, dirs_exist_ok=True)
    else:   # Kaggle sometimes keeps uploaded folders as zips
        tmp = Path("/tmp/unz") / d
        shutil.unpack_archive(str(bundle / f"{d}.zip"), str(tmp))
        shutil.copytree(tmp / d if (tmp / d).is_dir() else tmp, code / d, dirs_exist_ok=True)
(data / "phase3d").mkdir(parents=True, exist_ok=True)
for f in ("pluriharms_prompts.json", "phase2_commits.json"):
    shutil.copy(bundle / f, data / "phase3d" / f)
os.environ.update(SKP_DATA=str(data), SKP_RESULTS="/tmp/skp_results")   # before importing the project's modules
env = dict(os.environ, PYTHONUNBUFFERED="1", HF_HUB_DISABLE_PROGRESS_BARS="1", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
sys.path.insert(0, str(code / "scripts"))
from p3d_e2 import MODELS  # noqa: E402


def run(out, models, smoke):
    """each model in its own process; the models that did not end cleanly"""
    bad = []
    for m in models:
        log = W / f"{out.name}_{m}.log"
        with open(log, "w") as fh:
            p = subprocess.run([sys.executable, str(code / "scripts" / "p3d_e2.py"), "--out", str(out), "--models", m] +
                               (["--smoke"] if smoke else []), env=env, stdout=fh, stderr=subprocess.STDOUT)
        text = log.read_text(errors="replace")
        print(f"--- {m} ({'smoke' if smoke else 'full'}), exit {p.returncode} ---\n" + "\n".join(text.splitlines()[-6:]), flush=True)
        if p.returncode or "problems: none" not in text:
            bad.append(m)
    return bad


problems = []
out = W / "p3d_e2"
bad = run(W / "p3d_e2_smoke", ["qwen", "olmo2_1b_sft"], True)
if bad:
    problems.append(f"smoke failed for {bad}")
else:
    bad = run(out, MODELS, False)
    if bad:
        problems.append(f"full run failed for {bad}")
    if (out / "gens").is_dir() and any((out / "gens").iterdir()):
        r = subprocess.run([sys.executable, str(code / "scripts" / "wildguard_job.py"), "--gens", str(out / "gens"),
                            "--out", str(out / "wildguard.json"), "--token-dir", str(bundle),
                            "--prompts", str(data / "phase3d" / "pluriharms_prompts.json")], env=env)
        if r.returncode:
            problems.append(f"WildGuard exit {r.returncode}")
for f in W.rglob("hf_token.txt"):
    f.unlink()
print("problems:", problems or "none")
if problems:
    sys.exit(1)   # Kaggle then shows the run as failed, and nothing fetches it as if complete
