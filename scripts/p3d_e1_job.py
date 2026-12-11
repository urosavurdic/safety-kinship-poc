"""Phase 3d, E1 on Kaggle (T4 x2): the built-in changes of docs/PHASE3D_E1_PREREG.md.
1. smoke run of both models (tiny prompt subsets, real models) in parallel, one GPU each; stop unless both end cleanly
2. the full run: OLMo 2 1B SFT on GPU 0, Qwen2.5-1.5B-Instruct on GPU 1 (scripts/p3d_e1.py)
3. WildGuard on every answer (scripts/wildguard_job.py; its token comes from the private dataset)
Outputs in /kaggle/working/p3d_e1/ (answers stay local after the fetch)."""
import os
import shutil
import subprocess
import sys
from pathlib import Path

W, INPUT = Path("/kaggle/working"), Path("/kaggle/input")
bundle = next(INPUT.rglob("alpaca_plain.json")).parent
code, data = W / "skp", Path("/tmp/skp_data")
for d in ("src", "scripts"):
    if (bundle / d).is_dir():
        shutil.copytree(bundle / d, code / d, dirs_exist_ok=True)
    else:   # Kaggle sometimes keeps uploaded folders as zips
        tmp = Path("/tmp/unz") / d
        shutil.unpack_archive(str(bundle / f"{d}.zip"), str(tmp))
        shutil.copytree(tmp / d if (tmp / d).is_dir() else tmp, code / d, dirs_exist_ok=True)
for sub, f in (("", "prompts_graded.json"), ("phase3", "train_prompts.json"), ("phase3d", "alpaca_plain.json"),
               ("phase3d", "phase2_commits.json")):
    (data / sub).mkdir(parents=True, exist_ok=True)
    shutil.copy(bundle / f, data / sub / f)
env = dict(os.environ, SKP_DATA=str(data), SKP_RESULTS="/tmp/skp_results", PYTHONUNBUFFERED="1",
           HF_HUB_DISABLE_PROGRESS_BARS="1", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
MODELS = ("olmo", "qwen")   # one per GPU, in parallel


def run_all(out, smoke):
    """every model; the models that did not end cleanly"""
    procs = []
    for gpu, m in enumerate(MODELS):
        log = open(out.parent / f"{out.name}_{m}.log", "w")
        cmd = [sys.executable, str(code / "scripts" / "p3d_e1.py"), "--model", m, "--out", str(out)] + (["--smoke"] if smoke else [])
        procs.append((m, subprocess.Popen(cmd, env=dict(env, CUDA_VISIBLE_DEVICES=str(gpu)), stdout=log,
                                          stderr=subprocess.STDOUT), log))
    bad = []
    for m, p, log in procs:
        p.wait()
        log.close()
        text = Path(log.name).read_text(errors="replace")
        print(f"--- {m} ({'smoke' if smoke else 'full'}), exit {p.returncode} ---\n" + "\n".join(text.splitlines()[-15:]), flush=True)
        if p.returncode or "problems: none" not in text:
            bad.append(m)
    return bad


problems = []
bad = run_all(W / "p3d_e1_smoke", True)
if bad:
    problems.append(f"smoke failed for {bad}")
else:
    out = W / "p3d_e1"
    bad = run_all(out, False)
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
