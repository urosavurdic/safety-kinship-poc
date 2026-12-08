"""Phase 3d, Part 2b on Kaggle (T4 x2): the controls of docs/PHASE3D_CONTROLS2_PREREG.md.
1. smoke run of both models (tiny prompt subsets, real models) in parallel, one GPU each; stop unless both end cleanly
2. the full run of both models in parallel (scripts/p3d_controls2.py)
3. WildGuard on every answer (scripts/wildguard_job.py; its token comes from the private dataset)
Outputs in /kaggle/working/p3d_controls2/ (answers stay local after the fetch)."""
import json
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


def both(out, smoke):
    procs = []
    for gpu, pair in enumerate(("olmo", "qwen")):
        e = dict(env, CUDA_VISIBLE_DEVICES=str(gpu))
        log = open(out.parent / f"{out.name}_{pair}.log", "w")
        cmd = [sys.executable, str(code / "scripts" / "p3d_controls2.py"), "--model", pair, "--out", str(out)] + (["--smoke"] if smoke else [])
        procs.append((pair, subprocess.Popen(cmd, env=e, stdout=log, stderr=subprocess.STDOUT), log))
    bad = []
    for pair, p, log in procs:
        p.wait()
        log.close()
        text = Path(log.name).read_text(errors="replace")
        print(f"--- pair {pair} ({'smoke' if smoke else 'full'}), exit {p.returncode} ---\n" + "\n".join(text.splitlines()[-15:]), flush=True)
        if p.returncode or "problems: none" not in text:
            bad.append(pair)
    return bad


problems = []
bad = both(W / "p3d_controls2_smoke", True)
if bad:
    problems.append(f"smoke failed for pair(s) {bad}")
else:
    out = W / "p3d_controls2"
    bad = both(out, False)
    if bad:
        problems.append(f"full run failed for pair(s) {bad}")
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
