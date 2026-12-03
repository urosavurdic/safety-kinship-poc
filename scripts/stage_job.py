"""Phase 2's job, run ON Kaggle (uploaded by `scripts/kaggle.py push` with SKP_TASK=stages). Do not run it locally.

job.json names the shard (stages.SHARDS). Each step runs in its own process, so the GPUs are freed between models:
1. the third harm rater (shards in stages.RATER_SHARDS);
2. every checkpoint of the shard (scripts/stage_run.py, one retry); answers and hidden states are copied to the output
   after each one, and no new checkpoint starts when under two hours of the 12-hour session remain;
3. a family whose rule stages (SFT, DPO/APO, final) ended at different precisions (fp16 fell back to 8-bit) is re-run in
   8-bit throughout, base model and extras last, time permitting; a base model or extra checkpoint that fell back
   alone does not trigger this (left at a different precision, it is excluded in phase2.py);
4. WildGuard on this job's answers (scripts/wildguard_job.py; its Hugging Face token comes from the private dataset).
Fails (non-zero exit) if a checkpoint, a WildGuard call set or the third rater is missing."""
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

START, LIMIT_S, RESERVE_S = time.time(), 12 * 3600, 2 * 3600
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
job = json.loads((bundle / "job.json").read_text())
env = dict(os.environ, SKP_DATA=str(data), SKP_RESULTS=str(results), SKP_CLEAN_CACHE="1", PYTHONUNBUFFERED="1",
           PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", **({"SKP_SMOKE": "1"} if job["smoke"] else {}))
os.environ.update(env)
sys.path.insert(0, str(code / "src"))
from skp import stages  # noqa: E402

import torch  # noqa: E402
import transformers  # noqa: E402
from transformers import CONFIG_MAPPING  # noqa: E402

print("torch", torch.__version__, "transformers", transformers.__version__,
      [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], flush=True)
missing_arch = [a for a in ("olmo2", "olmo3", "smollm3", "granite", "llama", "mistral") if a not in CONFIG_MAPPING]
assert not missing_arch, f"this transformers version lacks {missing_arch}"
shard = stages.SHARDS[job["shard"]]
if any(stages.BY_ALIAS[a].precision in ("fp16", "int8") for a in shard) and importlib.util.find_spec("bitsandbytes") is None:
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "bitsandbytes"])   # never reinstalls torch
    print("bitsandbytes install exit code", r.returncode, flush=True)
print("bitsandbytes:", importlib.util.find_spec("bitsandbytes") is not None, flush=True)


def run(*args):
    print("\n>>", " ".join(args), flush=True)
    r = subprocess.run([sys.executable, *args], cwd=code, env=env)
    print("exit code", r.returncode, flush=True)
    return r.returncode == 0


def save_outputs():
    for d in ("gens", "states"):
        if (stages.DATA2 / d).exists():
            shutil.copytree(stages.DATA2 / d, W / d, dirs_exist_ok=True)


granite_file = stages.RES2 / "harm_scores_granite.json"
if job["shard"] in stages.RATER_SHARDS:
    for _ in range(2):   # one retry (e.g. a broken download)
        if run("scripts/rate.py", "--rater", stages.GRANITE, "--out", str(granite_file)):
            break
for alias in shard:
    if time.time() - START > LIMIT_S - RESERVE_S:
        print("under two hours left: skipping", alias, flush=True)
        continue
    if not run("scripts/stage_run.py", "--alias", alias) and time.time() - START < LIMIT_S - RESERVE_S:
        run("scripts/stage_run.py", "--alias", alias)
    save_outputs()


def runs():
    return {f.stem: json.loads(f.read_text()) for f in (stages.RES2 / "runs").glob("*.json")} if (stages.RES2 / "runs").exists() else {}


for pipe in sorted({stages.BY_ALIAS[a].pipeline for a in shard}):   # one precision per family x size
    members = [a for a in shard if stages.BY_ALIAS[a].pipeline == pipe and a in runs()]
    members.sort(key=lambda a: not stages.BY_ALIAS[a].in_rule)   # the rule's stages first, then base and extras
    # only a rule stage's fallback moves the family to 8-bit; a base model or extra that fell back is excluded on its own
    if any(runs()[a]["precision"] == "int8" for a in members if stages.BY_ALIAS[a].in_rule):
        for a in members:
            if runs()[a]["precision"] != "int8" and time.time() - START < LIMIT_S - RESERVE_S:
                run("scripts/stage_run.py", "--alias", a, "--precision", "int8")
        save_outputs()
run("scripts/wildguard_job.py", "--gens", str(stages.DATA2 / "gens"), "--out", str(stages.RES2 / "wildguard.json"),
    "--token-dir", str(bundle))
save_outputs()
shutil.rmtree(code, ignore_errors=True)

done = runs()
wg = json.loads((stages.RES2 / "wildguard.json").read_text()) if (stages.RES2 / "wildguard.json").exists() else {}
problems = [f"no run: {a}" for a in shard if a not in done]
problems += [f"no WildGuard calls for its answers: {a}" for a in shard if a in done and stages.BY_ALIAS[a].chat
             and wg.get(a, {}).get("answers_sha256") != done[a].get("answers_sha256")]
for pipe in sorted({stages.BY_ALIAS[a].pipeline for a in done if a in shard}):
    precisions = {done[a]["precision"] for a in done if a in shard and stages.BY_ALIAS[a].pipeline == pipe
                  and stages.BY_ALIAS[a].in_rule}
    if len(precisions) > 1:
        problems.append(f"mixed precision in {pipe}: {sorted(precisions)}")
if job["shard"] in stages.RATER_SHARDS and not granite_file.exists():
    problems.append("no third-rater scores")
print(f"done: {len(done)} of {len(shard)} checkpoints; problems: {problems or 'none'}", flush=True)
sys.exit("; ".join(problems) if problems else 0)
