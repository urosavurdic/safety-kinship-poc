"""Phase 3c's job, run on a cloud GPU: Kaggle (uploaded by `scripts/kaggle.py push` with SKP_TASK=p3c; no arguments)
or Colab (`python p3c_job.py --bundle /content/bundle --work /content/out`, the bundle unpacked from the zip that
`scripts/kaggle.py bundle` writes). Do not run it on the laptop.

job.json names the shard ("smoke_first": the smoke run first in the same session, as Kaggle's run job does):
- "smoke": five checkpoints on 40 prompts (two stage-1 points, the early re-run, the released base, a converted
  checkpoint), then one refinement round, which measures the stage-1 point between the two (checks the pipeline).
- "run": the planned checkpoints, then two refinement rounds of four stage-1 checkpoints each.
With two GPUs the checkpoints are split between them; with one they run in turn. No generation, no training, no gated
model: the job needs no token. Fails (non-zero exit) if a process fails or an expected run file or state file is
missing. The outputs (run files under results/, hidden states under phase3c/) land in the work folder as they are
written (on Colab, a Google Drive folder), and a rerun resumes from them."""
import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--bundle", help="the unpacked bundle (default: found under /kaggle/input)")
ap.add_argument("--work", default="/kaggle/working", help="where the outputs go")
ap.add_argument("--shard", choices=["smoke", "run"], help="override job.json (Colab runs the smoke, then the run)")
args = ap.parse_args()
W = Path(args.work)
bundle = Path(args.bundle) if args.bundle else next(Path("/kaggle/input").rglob("prompts_graded.json")).parent
code, data, results = Path("/tmp/skp_code"), Path("/tmp/skp_data"), W / "results"
if not args.shard and json.loads((bundle / "job.json").read_text()).get("smoke_first"):
    # Kaggle: the smoke run first, in the same session; the full run starts only if it passes
    if subprocess.run([sys.executable, __file__, "--bundle", str(bundle), "--work", str(W), "--shard", "smoke"]).returncode:
        print("problems: the smoke run failed, so the full run did not start", flush=True)
        sys.exit("the smoke run failed")
for d in ("src", "scripts"):
    if (bundle / d).is_dir():
        shutil.copytree(bundle / d, code / d, dirs_exist_ok=True)
    else:   # Kaggle sometimes keeps uploaded folders as zips
        tmp = Path("/tmp/unz") / d
        shutil.unpack_archive(str(bundle / f"{d}.zip"), str(tmp))
        shutil.copytree(tmp / d if (tmp / d).is_dir() else tmp, code / d, dirs_exist_ok=True)
data.mkdir(parents=True, exist_ok=True)
shutil.copy(bundle / "prompts_graded.json", data / "prompts_graded.json")
shard = args.shard or json.loads((bundle / "job.json").read_text())["shard"]
smoke = shard == "smoke"
env = dict(os.environ, SKP_DATA=str(data), SKP_RESULTS=str(results), PYTHONUNBUFFERED="1", HF_HUB_DISABLE_XET="1",
           HF_HUB_DISABLE_PROGRESS_BARS="1", HF_HUB_DOWNLOAD_TIMEOUT="120", HF_HUB_ETAG_TIMEOUT="60", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
           **({"SKP_SMOKE": "1"} if smoke else {}))
sys.path.insert(0, str(code / "src"))
os.environ.update({k: env[k] for k in ("SKP_DATA", "SKP_RESULTS")} | ({"SKP_SMOKE": "1"} if smoke else {}))
import torch  # noqa: E402
import transformers  # noqa: E402
from skp import pretraining as pt  # noqa: E402

N_GPU = min(2, torch.cuda.device_count())
saved = W / pt.NAME / "states"   # every state file is copied here as soon as it is written (SKP_STATES_COPY)
env["SKP_STATES_COPY"] = str(saved)
if saved.exists():   # a rerun after a disconnect: what was measured before counts as done (with its run file)
    shutil.copytree(saved, data / pt.NAME / "states", dirs_exist_ok=True)
print("torch", torch.__version__, "transformers", transformers.__version__,
      [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], flush=True)
assert N_GPU >= 1, "phase 3c needs a GPU"


def parallel(aliases):
    """measure the aliases, interleaved over the GPUs (so each gets early, late and post-training points), one process
    per GPU at the same time; True if all succeed"""
    procs = []
    for gpu in range(N_GPU):
        group = aliases[gpu::N_GPU]
        if not group:
            continue
        cmd = [sys.executable, "scripts/p3c_run.py", "measure", "--aliases", ",".join(group)]
        print(f"\n>> GPU {gpu}:", " ".join(cmd), flush=True)
        procs.append(subprocess.Popen(cmd, cwd=code, env=dict(env, CUDA_VISIBLE_DEVICES=str(gpu))))
    codes = [p.wait() for p in procs]
    print("exit codes", codes, flush=True)
    return all(c == 0 for c in codes)


def refine(round_):
    r = subprocess.run([sys.executable, "scripts/p3c_run.py", "refine", "--round", str(round_)], cwd=code, env=env,
                       capture_output=True, text=True)
    print(r.stdout, r.stderr, flush=True)
    return [a for a in (r.stdout.strip().splitlines() or [""])[-1].split(",") if a] if r.returncode == 0 else None


problems, expected = [], []
planned = pt.SMOKE_POINTS if smoke else [p.alias for p in pt.PLANNED]
expected += planned
if not parallel(planned):
    problems.append("a measuring process failed")
for k in range(1, (1 if smoke else pt.REFINE_ROUNDS) + 1):
    chosen = refine(k)
    if chosen is None:
        problems.append(f"refinement round {k} failed")
        break
    expected += chosen
    if smoke and chosen != ["s1_0001b_300"]:
        problems.append(f"the smoke run's refinement chose {chosen}, not the 1B checkpoint between step 0 and 21B")
    if chosen and not parallel(chosen):
        problems.append(f"a measuring process failed in refinement round {k}")
res, states = results / pt.NAME / "runs", data / pt.NAME / "states"
for a in expected:
    if not (res / f"{a}.json").exists():
        problems.append(f"no run file: {a}")
    problems += [f"no states: {a} {f}" for f in pt.FORMATS if not (states / f"{a}_{f}.npz").exists()]
shutil.rmtree(code, ignore_errors=True)
print("problems:", problems or "none", flush=True)
sys.exit("; ".join(problems) if problems else 0)
