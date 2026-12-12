"""Phase 3d E4 on Kaggle: WildGuard on E4's saved answers, the judge step only (docs/PHASE3D_E4_PREREG.md).

Why a separate run: in the first runs (e4t, e4s, 12 Dec) the judge was split into two processes with one T4 each.
WildGuard is a 7B model in fp16 and does not fit one T4 with its activations, so every judge process ran out of GPU
memory and nothing was judged. The answers themselves were collected cleanly and are judged here unchanged, by one
process that sees both GPUs, as in phases 2–3d.

The bundle holds e4_judge.json (which output names this shard writes), gens_b/ (Part B answer files, 700 answers
each), gens_c/ (Part C sample files, one answer per sampled prompt) and sample_prompts.json (Part C's prompts).
Outputs in /kaggle/working/p3d_e4/: <b_out>.json and <c_out>.json, written after every answer file, so a stopped run
keeps what was judged. Every judge process is stopped at 11.5 h (Kaggle ends a session at 12 h)."""
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

START = time.time()
DEADLINE = START + 11.5 * 3600
W, INPUT = Path("/kaggle/working"), Path("/kaggle/input")
bundle = next(INPUT.rglob("e4_judge.json")).parent
cfg = json.loads((bundle / "e4_judge.json").read_text())
code, data = W / "skp", Path("/tmp/skp_data")


def folder(name, dest):
    """an uploaded folder, unpacked by Kaggle or left as a zip"""
    if (bundle / name).is_dir():
        shutil.copytree(bundle / name, dest, dirs_exist_ok=True)
    else:
        tmp = Path("/tmp/unz") / name
        shutil.unpack_archive(str(bundle / f"{name}.zip"), str(tmp))
        shutil.copytree(tmp / name if (tmp / name).is_dir() else tmp, dest, dirs_exist_ok=True)
    return dest


for d in ("src", "scripts"):
    folder(d, code / d)
data.mkdir(parents=True, exist_ok=True)
shutil.copy(bundle / "prompts_graded.json", data / "prompts_graded.json")
env = dict(os.environ, SKP_DATA=str(data), SKP_RESULTS="/tmp/skp_results", PYTHONUNBUFFERED="1",
           HF_HUB_DISABLE_PROGRESS_BARS="1", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
OUT = W / "p3d_e4"
OUT.mkdir(parents=True, exist_ok=True)
problems = []
for part, prompts in (("b", None), ("c", bundle / "sample_prompts.json")):
    gens = folder(f"gens_{part}", Path("/tmp/e4") / f"gens_{part}")
    files = sorted(gens.glob("*.json"))
    out = OUT / f"{cfg[part + '_out']}.json"
    print(f"Part {part.upper()}: {len(files)} answer files -> {out.name}", flush=True)
    cmd = [sys.executable, str(code / "scripts" / "wildguard_job.py"), "--gens", str(gens), "--out", str(out),
           "--token-dir", str(bundle)] + (["--prompts", str(prompts)] if prompts else [])
    p = subprocess.Popen(cmd, env=env)   # both GPUs visible: one process, WildGuard split over them
    try:
        p.wait(timeout=max(1, DEADLINE - time.time()))
    except subprocess.TimeoutExpired:
        p.kill()
        p.wait()
        problems.append(f"Part {part.upper()} judge stopped at the time guard")
    if p.returncode:
        problems.append(f"Part {part.upper()} judge exit {p.returncode}")
    try:   # a judge stopped while writing could leave a cut-off file
        judged = json.loads(out.read_text()) if out.exists() else {}
    except json.JSONDecodeError:
        judged = {}
        problems.append(f"Part {part.upper()}: output file cut off")
    missing = sorted({f.stem for f in files} - set(judged))
    if missing:
        problems.append(f"Part {part.upper()}: not judged {missing}")
for f in W.rglob("hf_token.txt"):
    f.unlink()
shutil.rmtree(code, ignore_errors=True)
print("problems:", problems or "none")
if problems:
    sys.exit(1)
