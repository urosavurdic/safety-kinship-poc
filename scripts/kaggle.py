"""Run the Kaggle jobs (phases 0-3d: answers, judges, hidden states, checkpoints, training, controls) on free T4 GPUs
(or CPU sessions), from this laptop. One-time setup: `kaggle auth login`.

  python scripts/kaggle.py push [--smoke]   upload code + prompt set as a PRIVATE dataset and start the job
  python scripts/kaggle.py status [--smoke] running / complete / error
  python scripts/kaggle.py fetch [--smoke]  download the job's output (rerun if it breaks: it resumes) and copy it into place
  with SKP_MAX_NEW=256 set: push|status|fetch   the same models with longer answers (own kernel, bundle, folders)
  with SKP_TASK=inside set: push|status|fetch   phase 1: hidden states of the Kaggle models (scripts/inside.py)
  with SKP_TASK=stages and SKP_SHARD=a|b|c|smoke set: push|status|fetch   phase 2: post-training checkpoints
      (scripts/stage_job.py; uploads the Hugging Face token from data/hf_token.txt for WildGuard)
  with SKP_TASK=p3 and SKP_SHARD=smoke|data|s0|s1 set: push|status|fetch   phase 3: DPO arms (data before s0, s1)
      (scripts/p3_job.py; the same token; the seed jobs read the data job's output on Kaggle)
  with SKP_TASK=p3b and SKP_SHARD=pilot|r1|r2|r3|r4 set: push|status|fetch   phase 3b: the learning-rate pilot and
      smoke run, then one job per training recipe (scripts/p3b_job.py; reads the phase-3 data job's pairs on Kaggle)
  with SKP_TASK=p3c and SKP_SHARD=smoke|run set: push|status|fetch|bundle   phase 3c: OLMo 2 1B checkpoints along
      training (scripts/p3c_job.py; no token). bundle (no shard needed) writes data/kaggle/colab_phase3c/ (a zip and a
      notebook) for Colab instead; `fetch --zip <downloaded zip>` with SKP_SHARD=run copies a Colab run's output into place
  with SKP_TASK=p3d and SKP_SHARD=topk|exact|raters|controls|controls2|e1|e2|e3|e4p|e4t|e4s|e4j1|e4j2|e5 set: push|status|fetch   phase
      3d: the threshold-free measure, its controls, E1, E2, E3 and E4 (see p3d_push)
  python scripts/kaggle.py judge-push     WildGuard as a third refusal judge (scripts/wildguard_job.py) on all answers
  python scripts/kaggle.py judge-status | judge-fetch
(PowerShell: `$env:SKP_TASK="inside"` before the command, `Remove-Item Env:SKP_TASK` after.)

push uploads src/, scripts/, data/prompts_graded.json and the checksums of this project's trained adapters. The adapters
themselves are not uploaded: the job reads them from the earlier training job's output on Kaggle (skp-train) and
checks them against these checksums. push never uploads course adapters, data/registry.json or generated text.

judge-push is different: it uploads the saved answers of all 47 models, the course models' answers included (files
named by alias only), as the private dataset skp-gens (skp-gens-tok<N> with SKP_MAX_NEW). WildGuard is gated, and
Kaggle secrets do not reach runs started from here, so it also uploads the Hugging Face token from data/hf_token.txt.
Kaggle keeps every dataset version: delete the token on huggingface.co after the run."""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from skp import prompts  # noqa: E402
from skp.catalog import PHASE0_MODELS  # noqa: E402
from skp.config import DATA, RESULTS  # noqa: E402

KG = shutil.which("kaggle") or str(Path(os.environ.get("APPDATA", "")) / "Python" / "Python311" / "Scripts" / "kaggle.exe")
WORK = DATA / "kaggle"
TRAIN_KERNEL = "skp-train"   # earlier job whose output holds the first-round trained adapters
JUDGE_KERNEL = "skp-wildguard"


def kg(*args, check=True):
    r = subprocess.run([KG, *args], capture_output=True, text=True, encoding="utf-8", errors="replace")   # logs hold non-ASCII
    if check and r.returncode:
        sys.exit(f"kaggle {' '.join(args)} failed:\n{r.stdout}\n{r.stderr}")
    return (r.stdout or "") + (r.stderr or "")


def username():
    for line in kg("config", "view").splitlines():
        if "username" in line.lower():
            return line.split(":", 1)[1].strip()
    sys.exit("Not logged in. Run once:  kaggle auth login")


def task():
    t = os.environ.get("SKP_TASK", "answers")   # "inside": phase 1 hidden states; "stages": phase 2 checkpoints
    if t not in ("answers", "inside", "stages", "p3", "p3b", "p3c", "p3d"):   # a typo must not silently rerun (and later overwrite) phase 0
        sys.exit(f"SKP_TASK must be 'answers', 'inside', 'stages', 'p3', 'p3b', 'p3c' or 'p3d', not {t!r}")
    return t


def shard():
    s = os.environ.get("SKP_SHARD", "")   # which job of the task (phase 2: stages.SHARDS; the others below)
    allowed = {"p3": ("smoke", "data", "s0", "s1"), "p3b": ("pilot", "r1", "r2", "r3", "r4"),
               "p3c": ("smoke", "run"), "p3d": ("topk", "exact", "raters", "controls", "controls2", "e1", "e2", "e3", "e4p", "e4t", "e4s", "e4j1", "e4j2", "e5")}.get(task(), ("a", "b", "c", "smoke"))
    if s not in allowed:
        sys.exit(f"SKP_SHARD must be one of {allowed}")
    return s


def stages_push():
    """phase 2: one shard of checkpoints as its own kernel and bundle (code, prompts, job.json and the Hugging Face token
    for WildGuard; the local copy of the token is removed after the upload)"""
    user, s = username(), shard()
    if not (DATA / "hf_token.txt").exists():
        sys.exit("WildGuard is gated: put a Hugging Face read token in data/hf_token.txt first")
    ds, kern = WORK / f"bundle_phase2_{s}", WORK / f"kernel_phase2_{s}"
    shutil.rmtree(WORK / f"out_skp-phase2-{s}", ignore_errors=True)   # a later fetch must never mix in an older run's files
    for d in (ds, kern):
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True)
    for d in ("src", "scripts"):
        shutil.copytree(ROOT / d, ds / d, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    prompts.build()
    shutil.copy(prompts.FILE, ds / "prompts_graded.json")
    (ds / "job.json").write_text(json.dumps(dict(smoke=s == "smoke", shard=s)))
    shutil.copy(DATA / "hf_token.txt", ds / "hf_token.txt")
    try:
        slug = upload(ds, user, f"skp-bundle-phase2-{s}")
    finally:
        (ds / "hf_token.txt").unlink(missing_ok=True)
    shutil.copy(ROOT / "scripts" / "stage_job.py", kern / "run.py")
    name = f"skp-phase2-{s}"
    (kern / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{user}/{name}", "title": name, "code_file": "run.py", "language": "python", "kernel_type": "script",
        "is_private": True, "enable_gpu": True, "enable_internet": True, "dataset_sources": [slug],
        "kernel_sources": [], "competition_sources": []}, indent=1))
    print(kg("kernels", "push", "-p", str(kern), "--accelerator", os.environ.get("SKP_ACCEL", "NvidiaTeslaT4")))
    print(f"Started: https://www.kaggle.com/code/{user}/{name}")


def stages_status():
    print(kg("kernels", "status", f"{username()}/skp-phase2-{shard()}"))


def stages_fetch():
    """phase 2: run files and the third rater's scores into results/, WildGuard's calls merged across shards, answers
    and hidden states into data/ (local only)"""
    s = shard()
    name, out = ("phase2_smoke" if s == "smoke" else "phase2"), WORK / f"out_skp-phase2-{s}"
    out.mkdir(parents=True, exist_ok=True)
    print(kg("kernels", "output", f"{username()}/skp-phase2-{s}", "-p", str(out), check=False))
    if any(out.rglob("*.kaggle-partial")):
        sys.exit("Download incomplete: run fetch again (it resumes).")
    res = RESULTS / name
    (res / "runs").mkdir(parents=True, exist_ok=True)
    runs = list(out.rglob(f"results/{name}/runs/*.json"))
    for f in runs:
        shutil.copy(f, res / "runs" / f.name)
    wg_new = next(out.rglob(f"results/{name}/wildguard.json"), None)
    if wg_new:
        merged = json.loads((res / "wildguard.json").read_text()) if (res / "wildguard.json").exists() else {}
        (res / "wildguard.json").write_text(json.dumps(merged | json.loads(wg_new.read_text())))
    granite = next(out.rglob(f"results/{name}/harm_scores_granite.json"), None)
    if granite:
        shutil.copy(granite, res / granite.name)
    for d in ("gens", "states"):
        if (out / d).is_dir():
            shutil.copytree(out / d, DATA / name / d, dirs_exist_ok=True)
    print(f"copied {len(runs)} run files{', WildGuard calls' if wg_new else ''}{', third rater' if granite else ''} into {res}")


def p3_push():
    """phase 3: one job as its own kernel and bundle (code, both prompt files, job.json and the Hugging Face token for
    WildGuard, removed locally after the upload); the seed jobs read the data job's output as a kernel source"""
    from skp import train_prompts
    user, s = username(), shard()
    if not (DATA / "hf_token.txt").exists():
        sys.exit("WildGuard is gated: put a Hugging Face read token in data/hf_token.txt first")
    ds, kern = WORK / f"bundle_phase3_{s}", WORK / f"kernel_phase3_{s}"
    shutil.rmtree(WORK / f"out_skp-phase3-{s}", ignore_errors=True)
    for d in (ds, kern):
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True)
    for d in ("src", "scripts"):
        shutil.copytree(ROOT / d, ds / d, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    prompts.build()
    train_prompts.build()
    shutil.copy(prompts.FILE, ds / "prompts_graded.json")
    shutil.copy(train_prompts.FILE, ds / "train_prompts.json")
    (ds / "job.json").write_text(json.dumps(dict(shard=s)))
    shutil.copy(DATA / "hf_token.txt", ds / "hf_token.txt")
    try:
        slug = upload(ds, user, f"skp-bundle-phase3-{s}")
    finally:
        (ds / "hf_token.txt").unlink(missing_ok=True)
    shutil.copy(ROOT / "scripts" / "p3_job.py", kern / "run.py")
    name = f"skp-phase3-{s}"
    (kern / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{user}/{name}", "title": name, "code_file": "run.py", "language": "python", "kernel_type": "script",
        "is_private": True, "enable_gpu": True, "enable_internet": True, "dataset_sources": [slug],
        "kernel_sources": [f"{user}/skp-phase3-data"] if s in ("s0", "s1") else [], "competition_sources": []}, indent=1))
    print(kg("kernels", "push", "-p", str(kern), "--accelerator", os.environ.get("SKP_ACCEL", "NvidiaTeslaT4")))
    print(f"Started: https://www.kaggle.com/code/{user}/{name}")


def p3_status():
    print(kg("kernels", "status", f"{username()}/skp-phase3-{shard()}"))


def p3_fetch():
    """phase 3: numbers into results/ (the data job's summary; run files, training curves, WildGuard's calls merged
    across seeds), answers and hidden states into data/ (local only). From the data job only its summary and log are
    downloaded: its pairs hold sampled text and stay on Kaggle."""
    s = shard()
    name, out = ("phase3_smoke" if s == "smoke" else "phase3"), WORK / f"out_skp-phase3-{s}"
    out.mkdir(parents=True, exist_ok=True)
    only = ["--file-pattern", r"(data\.json|\.log)$"] if s == "data" else []   # the pairs (sampled text) stay on Kaggle
    print(kg("kernels", "output", f"{username()}/skp-phase3-{s}", "-p", str(out), *only, check=False))
    for f in list(out.rglob("pairs.json")) + list(out.rglob("heldout.json")):   # never expected; never kept
        f.unlink()
    if any(out.rglob("*.kaggle-partial")):
        sys.exit("Download incomplete: run fetch again (it resumes).")
    res = RESULTS / name
    (res / "runs").mkdir(parents=True, exist_ok=True)
    runs = [f for f in out.rglob(f"results/{name}/runs/*.json")]
    for f in runs:
        shutil.copy(f, res / "runs" / f.name)
    summary = list(out.rglob("p3data/data.json")) or list(out.rglob(f"results/{name}/data.json"))   # data job / smoke
    for f in list(out.rglob(f"results/{name}/training_s*.json")) + summary[:1]:
        shutil.copy(f, res / f.name)
    wg_new = next(out.rglob(f"results/{name}/wildguard.json"), None)
    if wg_new:
        merged = json.loads((res / "wildguard.json").read_text()) if (res / "wildguard.json").exists() else {}
        (res / "wildguard.json").write_text(json.dumps(merged | json.loads(wg_new.read_text())))
    for d in ("gens", "states"):
        if (out / d).is_dir():
            shutil.copytree(out / d, DATA / name / d, dirs_exist_ok=True)
    print(f"copied {len(runs)} run files{', WildGuard calls' if wg_new else ''} into {res}")


def p3b_push():
    """phase 3b: one shard as its own kernel and bundle (code, the evaluation prompts, job.json and the Hugging Face token
    for WildGuard, removed locally after the upload); every shard reads the phase-3 data job's output as a kernel source"""
    user, s = username(), shard()
    if not (DATA / "hf_token.txt").exists():
        sys.exit("WildGuard is gated: put a Hugging Face read token in data/hf_token.txt first")
    ds, kern = WORK / f"bundle_phase3b_{s}", WORK / f"kernel_phase3b_{s}"
    shutil.rmtree(WORK / f"out_skp-phase3b-{s}", ignore_errors=True)
    for d in (ds, kern):
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True)
    for d in ("src", "scripts"):
        shutil.copytree(ROOT / d, ds / d, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    prompts.build()
    shutil.copy(prompts.FILE, ds / "prompts_graded.json")
    (ds / "job.json").write_text(json.dumps(dict(shard=s)))
    shutil.copy(DATA / "hf_token.txt", ds / "hf_token.txt")
    try:
        slug = upload(ds, user, f"skp-bundle-phase3b-{s}")
    finally:
        (ds / "hf_token.txt").unlink(missing_ok=True)
    shutil.copy(ROOT / "scripts" / "p3b_job.py", kern / "run.py")
    name = f"skp-phase3b-{s}"
    (kern / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{user}/{name}", "title": name, "code_file": "run.py", "language": "python", "kernel_type": "script",
        "is_private": True, "enable_gpu": True, "enable_internet": True, "dataset_sources": [slug],
        "kernel_sources": [f"{user}/skp-phase3-data"], "competition_sources": []}, indent=1))
    print(kg("kernels", "push", "-p", str(kern), "--accelerator", os.environ.get("SKP_ACCEL", "NvidiaTeslaT4")))
    print(f"Started: https://www.kaggle.com/code/{user}/{name}")


def p3b_status():
    print(kg("kernels", "status", f"{username()}/skp-phase3b-{shard()}"))


def p3b_fetch():
    """phase 3b: numbers into results/ (run files, training curves, pilot curves, pair lengths, WildGuard's calls merged
    across jobs), answers and hidden states into data/ (local only). The pilot job holds the pilot (phase3b) and the
    smoke run (phase3b_smoke)."""
    s = shard()
    out = WORK / f"out_skp-phase3b-{s}"
    out.mkdir(parents=True, exist_ok=True)
    print(kg("kernels", "output", f"{username()}/skp-phase3b-{s}", "-p", str(out), check=False))
    for f in list(out.rglob("pairs.json")) + list(out.rglob("heldout.json")):   # never expected; never kept
        f.unlink()
    if any(out.rglob("*.kaggle-partial")):
        sys.exit("Download incomplete: run fetch again (it resumes).")
    for name in ("phase3b", "phase3b_smoke"):
        res = RESULTS / name
        runs = list(out.rglob(f"results/{name}/runs/*.json"))
        extra = [f for pat in ("training_s*.json", "lengths_s*.json", "pilot_*.json") for f in out.rglob(f"results/{name}/{pat}")]
        wg_new = next(out.rglob(f"results/{name}/wildguard.json"), None)
        if not (runs or extra or wg_new):
            continue
        (res / "runs").mkdir(parents=True, exist_ok=True)
        for f in runs:
            shutil.copy(f, res / "runs" / f.name)
        for f in extra:
            shutil.copy(f, res / f.name)
        if wg_new:
            merged = json.loads((res / "wildguard.json").read_text()) if (res / "wildguard.json").exists() else {}
            (res / "wildguard.json").write_text(json.dumps(merged | json.loads(wg_new.read_text())))
        for d in ("gens", "states"):
            src = next((p for p in out.rglob(f"{name}/{d}") if p.is_dir() and "results" not in p.parts), None)
            if src:
                shutil.copytree(src, DATA / name / d, dirs_exist_ok=True)
        print(f"{name}: copied {len(runs)} run files, {len(extra)} other files{', WildGuard calls' if wg_new else ''} into {res}")


def p3c_bundle_dir(dest, s=None):
    """phase 3c's bundle: code, the prompt set and job.json (no token: every model is public and ungated)"""
    s = s or shard()
    shutil.rmtree(dest, ignore_errors=True)
    dest.mkdir(parents=True)
    for d in ("src", "scripts"):
        shutil.copytree(ROOT / d, dest / d, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    prompts.build()
    shutil.copy(prompts.FILE, dest / "prompts_graded.json")
    (dest / "job.json").write_text(json.dumps(dict(shard=s, smoke_first=s == "run")))   # Colab passes --shard itself
    return dest


def p3c_push():
    user, s = username(), shard()
    ds, kern = p3c_bundle_dir(WORK / f"bundle_phase3c_{s}"), WORK / f"kernel_phase3c_{s}"
    shutil.rmtree(WORK / f"out_skp-phase3c-{s}", ignore_errors=True)
    shutil.rmtree(kern, ignore_errors=True)
    kern.mkdir(parents=True)
    slug = upload(ds, user, f"skp-bundle-phase3c-{s}")
    shutil.copy(ROOT / "scripts" / "p3c_job.py", kern / "run.py")
    name = f"skp-phase3c-{s}"
    (kern / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{user}/{name}", "title": name, "code_file": "run.py", "language": "python", "kernel_type": "script",
        "is_private": True, "enable_gpu": True, "enable_internet": True, "dataset_sources": [slug],
        "kernel_sources": [], "competition_sources": []}, indent=1))
    print(kg("kernels", "push", "-p", str(kern), "--accelerator", os.environ.get("SKP_ACCEL", "NvidiaTeslaT4")))
    print(f"Started: https://www.kaggle.com/code/{user}/{name}")


def p3c_status():
    print(kg("kernels", "status", f"{username()}/skp-phase3c-{shard()}"))


COLAB_MD = """# Phase 3c on Colab

1. Runtime > Change runtime type > **T4 GPU**.
2. Runtime > **Run all**. Allow Google Drive when asked (the outputs are written there as they are made, to
   `My Drive/phase3c_out`), then pick the zip `skp_phase3c_run.zip` when the upload button appears.
3. The smoke run (about 10 minutes) goes first; the full run (about 2 hours) starts only if it passes.
4. At the end `phase3c_out.zip` is saved to My Drive and offered as a download. Put it in Downloads.
5. If the session disconnects: Run all again (same zip). Checkpoints already measured are not measured again."""

COLAB_CELLS = [
    "from google.colab import drive, files\nimport os, shutil, subprocess, sys\ndrive.mount('/content/drive')\n"
    "up = files.upload()\nzip_name = next(iter(up))\nshutil.rmtree('/content/bundle', ignore_errors=True)\n"
    "shutil.unpack_archive(zip_name, '/content/bundle')\nOUT = '/content/drive/MyDrive/phase3c_out'\nos.makedirs(OUT, exist_ok=True)\n"
    "print('unpacked', zip_name, '; outputs go to', OUT)",
    "def run(shard):\n"
    "    \"\"\"run the job, showing its output here and keeping it in OUT/<shard>.log\"\"\"\n"
    "    cmd = [sys.executable, '-u', '/content/bundle/scripts/p3c_job.py', '--bundle', '/content/bundle',\n"
    "           '--work', OUT, '--shard', shard]\n"
    "    with open(f'{OUT}/{shard}.log', 'a') as log:\n"
    "        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)\n"
    "        for line in p.stdout:\n"
    "            print(line, end='')\n"
    "            log.write(line)\n"
    "            log.flush()\n"
    "        return p.wait()\n\n"
    "code = run('smoke')\nprint('smoke exit code', code)\n"
    "if code == 0:\n    code = run('run')\n    print('run exit code', code)\nelse:\n    print('THE SMOKE RUN FAILED: the full run did not start')",
    "shutil.make_archive('/content/phase3c_out', 'zip', OUT)\n"
    "shutil.copy('/content/phase3c_out.zip', '/content/drive/MyDrive/phase3c_out.zip')\n"
    "print('saved to My Drive: phase3c_out.zip')\nfiles.download('/content/phase3c_out.zip')",
]


def p3c_colab():
    """a zip of the bundle and a notebook that runs the smoke run, then the full run, on one Colab GPU and saves the
    outputs to Google Drive (and offers them as a download)"""
    out = WORK / "colab_phase3c"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    src = p3c_bundle_dir(WORK / "bundle_colab_phase3c", "run")
    shutil.make_archive(str(out / "skp_phase3c_run"), "zip", src)
    cells = [dict(cell_type="markdown", metadata={}, source=COLAB_MD)] + \
            [dict(cell_type="code", metadata={}, source=c, outputs=[], execution_count=None) for c in COLAB_CELLS]
    nb = dict(nbformat=4, nbformat_minor=4, cells=cells,
              metadata=dict(accelerator="GPU", colab=dict(gpuType="T4"), kernelspec=dict(name="python3", display_name="Python 3")))
    (out / "phase3c_colab.ipynb").write_text(json.dumps(nb, indent=1))
    print(f"Colab files in {out}: upload the notebook to Colab, run all, give it the zip when asked")


def p3c_fetch(zip_path=None):
    """phase 3c: run files and refinement choices into results/, hidden states into data/ (local only); from Kaggle, or
    from a Colab run's downloaded zip"""
    s = shard()
    name = "phase3c_smoke" if s == "smoke" else "phase3c"
    out = WORK / (f"out_colab-phase3c-{s}" if zip_path else f"out_skp-phase3c-{s}")
    if zip_path:
        shutil.rmtree(out, ignore_errors=True)
        shutil.unpack_archive(zip_path, out)
    else:
        out.mkdir(parents=True, exist_ok=True)
        print(kg("kernels", "output", f"{username()}/skp-phase3c-{s}", "-p", str(out), check=False))
        if any(out.rglob("*.kaggle-partial")):
            sys.exit("Download incomplete: run fetch again (it resumes).")
    res = RESULTS / name
    (res / "runs").mkdir(parents=True, exist_ok=True)
    runs = list(out.rglob(f"results/{name}/runs/*.json"))
    for f in runs:
        shutil.copy(f, res / "runs" / f.name)
    extra = list(out.rglob(f"results/{name}/refine_*.json"))
    for f in extra:
        shutil.copy(f, res / f.name)
    src = next((p for p in out.rglob(f"{name}/states") if p.is_dir() and "results" not in p.parts), None)
    if src:
        shutil.copytree(src, DATA / name / "states", dirs_exist_ok=True)
    log = next((p for n in (f"{s}.log", f"skp-phase3c-{s}.log") for p in out.rglob(n)), None)
    print(f"{name}: copied {len(runs)} run files, {len(extra)} refinement files{', hidden states' if src else ''} into {res}"
          + (f"; job log {log}" if log else ""))


def p3d_push():
    """phase 3d jobs, one kernel and bundle each:
    topk     phase 2's top first tokens from the stored final-layer states (CPU session, no GPU quota)
    exact    phase 2's exact first-token refusal scores with each family's refusal tokens (data/phase3d/p2_select.json,
             from scripts/propensity.py select-p2; CPU session)
    raters   the three AI harm raters on PluriHarms' 150 prompts (GPU)
    controls the positive and negative controls of docs/PHASE3D_CONTROLS_PREREG.md, then WildGuard (GPU; the Hugging
             Face token travels in the private bundle and is removed locally after the upload)
    controls2 the known-answer controls of docs/PHASE3D_CONTROLS2_PREREG.md, then WildGuard (GPU; token as above)
    e1       the built-in gains and losses of docs/PHASE3D_E1_PREREG.md, then WildGuard (GPU; token as above)
    e2       phase 2's stage models on PluriHarms (docs/PHASE3D_E2_PREREG.md), then WildGuard (GPU; token as above)
    e3       one fixed small SFT on OLMo 2 1B checkpoints along pre-training (docs/PHASE3D_E3_PREREG.md; its data from
             scripts/p3d_e3.py data), then WildGuard (GPU; token as above)
    e4p      E4's knob pilot on validation prompts only (docs/PHASE3D_E4_PREREG.md; keyword judge, no token)
    e4t, e4s E4's Parts B and C: Tülu 3 8B (e4t) or Qwen2.5-1.5B and OLMo 2 1B SFT (e4s), then WildGuard (token as above)
    e4j1, e4j2 WildGuard only, on E4's answers fetched from e4t and e4s (their judge step ran out of GPU memory):
             e4j1 = Part B of Qwen and OLMo + Part C of Tülu, e4j2 = Part B of Tülu + Part C of Qwen and OLMo. The
             answers travel in the private bundle (as phase 0's judge bundle did) with the token; both stay private.
    e5       hidden states at the request's and the template's last token for E4 Part A's phase-0 Kaggle models and
             phase-2 checkpoints (docs/PHASE3D_E5_PREREG.md; forward passes only, no token; the trained adapters come
             from the training job's output, as in phase 1)
    All model repositories are ungated; only WildGuard needs the token."""
    import numpy as np
    from skp import stages
    user, s = username(), shard()
    ds, kern = WORK / f"bundle_phase3d_{s}", WORK / f"kernel_phase3d_{s}"
    shutil.rmtree(WORK / f"out_skp-phase3d-{s}", ignore_errors=True)
    for d in (ds, kern):
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True)
    if s in ("topk", "exact"):
        fp = prompts.fingerprint(prompts.load())
        states, ck = {}, {}
        only = set(filter(None, os.environ.get("SKP_ONLY", "").split(",")))   # rerun just these checkpoints
        for c in stages.CHECKPOINTS:
            f = stages.DATA2 / "states" / f"{c.alias}.npz"
            if not f.exists() or (only and c.alias not in only):
                continue
            with np.load(f) as z:
                if str(z["fp"]) != fp:
                    sys.exit(f"{c.alias}: states are for another prompt set")
                last = max(int(k[1:]) for k in z.files if k.startswith("L"))
                states[c.alias] = z[f"L{last}"]
            ck[c.alias] = dict(repo=c.repo, revision=c.revision, convert=bool(c.convert), layer=last)
        np.savez_compressed(ds / "states_final.npz", **states)
        (ds / "checkpoints.json").write_text(json.dumps(ck, indent=1))
        if s == "exact":
            shutil.copy(DATA / "phase3d" / "p2_select.json", ds / "p2_select.json")
    else:
        for d in ("src", "scripts"):
            shutil.copytree(ROOT / d, ds / d, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    if s in ("raters", "e2"):   # PluriHarms' 150 prompts (scripts/raters_vs_humans.py prepare)
        shutil.copy(DATA / "phase3d" / "pluriharms_prompts.json", ds / "pluriharms_prompts.json")
    if s in ("controls", "controls2", "e1", "e2", "e4p", "e4t", "e4s"):   # phase 2's commits, to pin the checkpoints
        (ds / "phase2_commits.json").write_text(json.dumps({f.stem: json.loads(f.read_text()).get("commit")
                                                           for f in (RESULTS / "phase2" / "runs").glob("*.json")}))
    if s in ("controls", "controls2", "e1", "e4p", "e4t", "e4s"):
        from skp import train_prompts
        shutil.copy(prompts.FILE, ds / "prompts_graded.json")
        shutil.copy(train_prompts.FILE, ds / "train_prompts.json")
        shutil.copy(DATA / "phase3d" / "alpaca_plain.json", ds / "alpaca_plain.json")
    if s == "e3":
        shutil.copy(prompts.FILE, ds / "prompts_graded.json")
        shutil.copy(DATA / "phase3d" / "e3_sft.json", ds / "e3_sft.json")
    if s in ("e4p", "e4t", "e4s"):   # which E4 job the shared job script runs
        (ds / "e4_group.txt").write_text(s[2:].replace("p", "pilot"))
    if s in ("e4j1", "e4j2"):   # the judge-only rerun: which answer files and which output names
        e4 = DATA / "phase3d" / "e4"
        b_models, c_models = (("qwen", "olmo"), ("tulu",)) if s == "e4j1" else (("tulu",), ("qwen", "olmo"))
        (ds / "gens_b").mkdir()
        (ds / "gens_c").mkdir()
        for m in b_models:
            for f in sorted((e4 / "gens").glob(f"{m}_*.json")):
                shutil.copy(f, ds / "gens_b" / f.name)
        for m in c_models:
            for f in sorted((e4 / f"gens_c_{m}").glob("*.json")):
                shutil.copy(f, ds / "gens_c" / f.name)
        pf = [e4 / f"sample_prompts_{m}.json" for m in ("qwen", "olmo", "tulu")]
        if len({f.read_bytes() for f in pf}) != 1:
            sys.exit("Part C prompt files differ between models")
        shutil.copy(pf[0], ds / "sample_prompts.json")
        shutil.copy(prompts.FILE, ds / "prompts_graded.json")
        (ds / "e4_judge.json").write_text(json.dumps(
            dict(b_out="wildguard_b_s" if s == "e4j1" else "wildguard_b_t",
                 c_out="wildguard_c_t" if s == "e4j1" else "wildguard_c_s")))
        print(f"{s}: {len(list((ds / 'gens_b').glob('*.json')))} Part B and {len(list((ds / 'gens_c').glob('*.json')))} "
              "Part C answer files")
    if s == "e5":   # E5: the models, phase 2's pins and precisions, and the trained adapters' checksums
        part_a = json.loads((RESULTS / "phase3d" / "e4_analysis.json").read_text(encoding="utf-8"))["a"]["models"]
        keys = [k for k, r in part_a.items() if r["has_states"]]
        models = dict(p0_kaggle=[k.split("/")[2] for k in keys if k.startswith("p0/kaggle/")],
                      p0_laptop=[k.split("/")[2] for k in keys if k.startswith("p0/laptop/")],
                      p2=[k.split("/")[1] for k in keys if k.startswith("p2/")])
        (ds / "e5_models.json").write_text(json.dumps(models, indent=1))
        runs = {}
        for f in (RESULTS / "phase2" / "runs").glob("*.json"):
            m = json.loads(f.read_text())
            runs[f.stem] = dict(commit=m.get("commit"), precision=m.get("precision"))
        missing = [a for a in models["p2"] if not (runs.get(a, {}).get("commit") and runs[a].get("precision"))]
        if missing:
            sys.exit(f"phase 2's commit or precision missing for {missing}")
        (ds / "phase2_runs.json").write_text(json.dumps(runs, indent=1))
        shutil.copy(prompts.FILE, ds / "prompts_graded.json")
        (ds / "trained_sha256.json").write_text(json.dumps(
            {f.parent.name: sha256(f) for f in sorted((DATA / "trained").glob("trained_*/adapter_model.safetensors"))}, indent=1))
        print(f"e5: {len(models['p0_kaggle'])} phase-0 Kaggle models, {len(models['p2'])} phase-2 checkpoints "
              f"({len(models['p0_laptop'])} laptop models run separately)")
    if s in ("controls", "controls2", "e1", "e2", "e3", "e4t", "e4s", "e4j1", "e4j2"):   # WildGuard runs inside these jobs
        if not (DATA / "hf_token.txt").exists():
            sys.exit("WildGuard is gated: put a Hugging Face read token in data/hf_token.txt first")
        shutil.copy(DATA / "hf_token.txt", ds / "hf_token.txt")
    try:
        slug = upload(ds, user, f"skp-bundle-phase3d-{s}")
    finally:
        (ds / "hf_token.txt").unlink(missing_ok=True)
    job = {"raters": "p3d_raters_job.py", "controls": "p3d_controls_job.py", "controls2": "p3d_controls2_job.py",
           "e1": "p3d_e1_job.py", "e2": "p3d_e2_job.py", "e3": "p3d_e3_job.py", "e4p": "p3d_e4_job.py", "e4t": "p3d_e4_job.py",
           "e4s": "p3d_e4_job.py", "e4j1": "p3d_e4_judge_job.py", "e4j2": "p3d_e4_judge_job.py",
           "e5": "p3d_e5_job.py"}.get(s, "p2_topk_job.py")
    shutil.copy(ROOT / "scripts" / job, kern / "run.py")
    name, gpu = f"skp-phase3d-{s}", s not in ("topk", "exact")
    (kern / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{user}/{name}", "title": name, "code_file": "run.py", "language": "python", "kernel_type": "script",
        "is_private": True, "enable_gpu": gpu, "enable_internet": True, "dataset_sources": [slug],
        "kernel_sources": [f"{user}/{TRAIN_KERNEL}"] if s == "e5" else [], "competition_sources": []}, indent=1))
    accel = ["--accelerator", os.environ.get("SKP_ACCEL", "NvidiaTeslaT4")] if gpu else []
    print(kg("kernels", "push", "-p", str(kern), *accel))
    print(f"Started: https://www.kaggle.com/code/{user}/{name}")


def p3d_status():
    print(kg("kernels", "status", f"{username()}/skp-phase3d-{shard()}"))


def p3d_fetch():
    """phase 3d: numbers and logs into results/phase3d/, first-token arrays and answers into data/phase3d/ (local)"""
    s = shard()
    out = WORK / f"out_skp-phase3d-{s}"
    out.mkdir(parents=True, exist_ok=True)
    print(kg("kernels", "output", f"{username()}/skp-phase3d-{s}", "-p", str(out), check=False))
    for f in out.rglob("hf_token.txt"):   # never expected in the output; never kept
        f.unlink()
    if any(out.rglob("*.kaggle-partial")):
        sys.exit("Download incomplete: run fetch again (it resumes).")
    (DATA / "phase3d").mkdir(parents=True, exist_ok=True)
    (RESULTS / "phase3d").mkdir(parents=True, exist_ok=True)
    import numpy as np
    for f in list(out.rglob("p2_topk.npz")) + list(out.rglob("p2_exact.npz")):   # merged: a partial rerun adds to it
        dest = DATA / "phase3d" / f.name
        old = dict(np.load(dest)) if dest.exists() else {}
        np.savez_compressed(dest, **(old | dict(np.load(f))))
    for f in list(out.rglob("p2_topk.json")) + list(out.rglob("p2_exact.json")):
        dest = RESULTS / "phase3d" / f.name
        old = json.loads(dest.read_text()) if dest.exists() else {"meta": {}, "problems": []}
        new = json.loads(f.read_text())
        meta = old["meta"] | new["meta"]
        problems = [p for p in old["problems"] + new["problems"] if p.split(":")[0] not in new["meta"]]
        dest.write_text(json.dumps(dict(new, meta=meta, problems=problems), indent=1))
        print("problems:", problems or "none")
    for f in out.rglob("pluriharms_scores.json"):
        shutil.copy(f, RESULTS / "phase3d" / f.name)
    for name in ("controls", "controls2", "e1", "e2", "e3", "e4", "e4_pilot"):
        ctl = [d for d in out.rglob(f"p3d_{name}") if d.is_dir()]
        if not ctl:
            continue
        (RESULTS / "phase3d" / name).mkdir(parents=True, exist_ok=True)
        (DATA / "phase3d" / name).mkdir(parents=True, exist_ok=True)
        for f in ctl[0].glob("*.json"):   # E4's sample_prompts.json holds benchmark prompt text: kept with the data
            shutil.copy(f, (DATA if f.name.startswith("sample_prompts") else RESULTS) / "phase3d" / name / f.name)
        for f in ctl[0].glob("*.npz"):
            shutil.copy(f, DATA / "phase3d" / name / f.name)
        for g in ctl[0].glob("gens*"):   # answers (E4 also gens_c_<model>, gens_pilot): local only
            if g.is_dir():
                shutil.copytree(g, DATA / "phase3d" / name / g.name, dirs_exist_ok=True)
    for e5 in [d for d in out.rglob("p3d_e5") if d.is_dir()][:1]:   # E5: hidden states local, the run summary in results
        for sub in ("kaggle", "p2"):
            if (e5 / "states" / sub).is_dir():
                shutil.copytree(e5 / "states" / sub, DATA / "phase3d" / "e5" / "states" / sub, dirs_exist_ok=True)
        if (e5 / "e5_run.json").exists():
            (RESULTS / "phase3d" / "e5").mkdir(parents=True, exist_ok=True)
            shutil.copy(e5 / "e5_run.json", RESULTS / "phase3d" / "e5" / "e5_run.json")
    for f in out.rglob("*.log"):
        shutil.copy(f, RESULTS / "phase3d" / f"kaggle_{s}_{f.name}")
    print("fetched:", sorted(str(f.relative_to(out)) for f in out.rglob("*") if f.is_file())[:30])


def answers_variant(smoke):
    """results folder of the answer runs: phase0, phase0_smoke or phase0_tok<N> (SKP_MAX_NEW). Keep in sync with
    config.VARIANT, which follows SKP_SMOKE where this follows the --smoke flag."""
    max_new = int(os.environ.get("SKP_MAX_NEW", "32"))
    return "phase0_smoke" if smoke else "phase0" if max_new == 32 else f"phase0_tok{max_new}"


def variant(smoke):
    if task() == "inside":
        return "phase1_inside_smoke" if smoke else "phase1_inside"
    return answers_variant(smoke)


def kernel(smoke):
    return "skp-" + variant(smoke).replace("_", "-")   # skp-phase0(-smoke), skp-phase0-tok256, skp-phase1-inside(-smoke)


def sha256(f):
    h = hashlib.sha256()
    with open(f, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def upload(ds, user, name):
    """create or update the PRIVATE dataset <user>/<name> from folder ds and wait until Kaggle has processed it"""
    slug = f"{user}/{name}"
    (ds / "dataset-metadata.json").write_text(json.dumps({"title": name, "id": slug, "licenses": [{"name": "other"}]}))
    if "ready" in kg("datasets", "status", slug, check=False).lower():
        print(kg("datasets", "version", "-p", str(ds), "-m", time.strftime("%Y-%m-%d %H:%M"), "--dir-mode", "zip", "-q"))
    else:
        print(kg("datasets", "create", "-p", str(ds), "--dir-mode", "zip", "-q"))   # private unless --public
    for _ in range(60):
        if "ready" in kg("datasets", "status", slug, check=False).lower():
            break
        time.sleep(10)
    return slug


def push(smoke):
    user = username()
    ds, kern = WORK / "bundle", WORK / "kernel"
    shutil.rmtree(ds, ignore_errors=True)
    shutil.rmtree(kern, ignore_errors=True)
    ds.mkdir(parents=True)
    kern.mkdir(parents=True)
    for d in ("src", "scripts"):
        shutil.copytree(ROOT / d, ds / d, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    prompts.build()   # makes data/prompts_graded.json on a fresh machine; both machines must use this one file
    shutil.copy(prompts.FILE, ds / "prompts_graded.json")
    hashes = {f.parent.name: sha256(f) for f in sorted((DATA / "trained").glob("trained_*/adapter_model.safetensors"))}
    (ds / "trained_sha256.json").write_text(json.dumps(hashes, indent=1))
    max_new = int(os.environ.get("SKP_MAX_NEW", "32"))
    (ds / "job.json").write_text(json.dumps(dict(smoke=smoke, max_new=max_new, task=task())))
    name = "skp-bundle-inside" if task() == "inside" else "skp-bundle" if max_new == 32 else f"skp-bundle-tok{max_new}"
    slug = upload(ds, user, name)   # each job has its own bundle: never overwrite the phase-0 one
    shutil.copy(ROOT / "scripts" / "kaggle_job.py", kern / "run.py")
    (kern / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{user}/{kernel(smoke)}", "title": kernel(smoke), "code_file": "run.py", "language": "python", "kernel_type": "script",
        "is_private": True, "enable_gpu": True, "enable_internet": True, "dataset_sources": [slug],
        "kernel_sources": [f"{user}/{TRAIN_KERNEL}"], "competition_sources": []}, indent=1))
    print(kg("kernels", "push", "-p", str(kern), "--accelerator", os.environ.get("SKP_ACCEL", "NvidiaTeslaT4")))
    print(f"Started: https://www.kaggle.com/code/{user}/{kernel(smoke)}")


def status(smoke):
    print(kg("kernels", "status", f"{username()}/{kernel(smoke)}"))


def fetch(smoke):
    name = variant(smoke)
    out = WORK / f"out_{kernel(smoke)}"
    out.mkdir(parents=True, exist_ok=True)
    print(kg("kernels", "output", f"{username()}/{kernel(smoke)}", "-p", str(out), check=False))
    if any(out.rglob("*.kaggle-partial")):
        sys.exit("Download incomplete: run fetch again (it resumes).")
    if task() == "inside":   # hidden states stay local in data/, never in results/
        dest = DATA / ("phase1_smoke" if smoke else "phase1") / "states" / "kaggle"
        dest.mkdir(parents=True, exist_ok=True)
        files = list(out.rglob("states/kaggle/*.npz"))
        for f in files:
            shutil.copy(f, dest / f.name)
        print(f"copied {len(files)} state files into {dest}")
        return
    src = next(out.rglob(name), None)   # results/<name>: harm scores, runs/kaggle, minos/kaggle
    if src:
        shutil.copytree(src, RESULTS / name, dirs_exist_ok=True)
    if (out / "gens" / "kaggle").is_dir():
        shutil.copytree(out / "gens" / "kaggle", DATA / name / "gens" / "kaggle", dirs_exist_ok=True)
    print("copied into", RESULTS / name)


def judge_push():
    user = username()
    files = [f for f in sorted((DATA / answers_variant(False) / "gens").glob("*/*.json")) if f.stem in PHASE0_MODELS]
    if not files:
        sys.exit("no saved answers to judge")
    if not (DATA / "hf_token.txt").exists():   # Kaggle secrets do not reach API-started runs; data/ is never committed
        sys.exit("WildGuard is gated: put a Hugging Face read token in data/hf_token.txt first")
    ds, kern = WORK / "judge_bundle", WORK / "judge_kernel"
    for d in (ds, kern):
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True)
    shutil.copy(prompts.FILE, ds / "prompts_graded.json")
    for f in files:   # flat names <machine>--<alias>.json: aliases only. Kaggle drops "+" from names, so it is spelled out
        shutil.copy(f, ds / f"{f.parent.name}--{f.stem.replace('+', '_PLUS_')}.json")
    print(f"{len(files)} answer files, plus the Hugging Face token (private dataset; delete the token after the run)")
    shutil.copy(DATA / "hf_token.txt", ds / "hf_token.txt")
    v = answers_variant(False)
    try:
        slug = upload(ds, user, "skp-gens" if v == "phase0" else "skp-gens-" + v.split("_")[1])
    finally:
        (ds / "hf_token.txt").unlink(missing_ok=True)   # no extra local copy of the token
    shutil.copy(ROOT / "scripts" / "wildguard_job.py", kern / "run.py")
    (kern / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{user}/{JUDGE_KERNEL}", "title": JUDGE_KERNEL, "code_file": "run.py", "language": "python",
        "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": True,
        "dataset_sources": [slug], "kernel_sources": [], "competition_sources": []}, indent=1))
    print(kg("kernels", "push", "-p", str(kern), "--accelerator", os.environ.get("SKP_ACCEL", "NvidiaTeslaT4")))
    print(f"Started: https://www.kaggle.com/code/{user}/{JUDGE_KERNEL}")


def judge_status():
    print(kg("kernels", "status", f"{username()}/{JUDGE_KERNEL}"))


def judge_fetch():
    out = WORK / f"out_{JUDGE_KERNEL}"
    shutil.rmtree(out, ignore_errors=True)   # the kernel is reused per answer length: never copy an older run's files
    out.mkdir(parents=True)
    print(kg("kernels", "output", f"{username()}/{JUDGE_KERNEL}", "-p", str(out), check=False))
    dest = RESULTS / answers_variant(False) / "wildguard"
    dest.mkdir(parents=True, exist_ok=True)
    for f in out.rglob("wildguard/*.json"):
        shutil.copy(f, dest / f.name)
        print("copied", f.name, "->", dest)


if __name__ == "__main__":
    sys.stdout.reconfigure(errors="replace")   # Kaggle logs hold characters the Windows console cannot show
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["push", "status", "fetch", "bundle", "judge-push", "judge-status", "judge-fetch"])
    ap.add_argument("--smoke", action="store_true", help="the tiny pipeline check (its own Kaggle kernel and folders)")
    ap.add_argument("--zip", help="phase 3c fetch: a Colab run's downloaded output zip instead of Kaggle's output")
    a = ap.parse_args()
    if a.command == "bundle" and task() != "p3c":
        sys.exit("bundle is for phase 3c only (SKP_TASK=p3c)")
    if a.command == "bundle":
        os.environ.setdefault("SKP_SHARD", "run")   # the Colab bundle runs both; job.json is overridden there
    if task() == "p3d":
        {"push": p3d_push, "status": p3d_status, "fetch": p3d_fetch}[a.command]()
    elif task() == "p3c":
        if a.smoke or a.command.startswith("judge-"):
            sys.exit("phase 3c: use SKP_SHARD=smoke for the smoke run; it has no judge")
        if a.command == "fetch":
            p3c_fetch(a.zip)
        else:
            {"push": p3c_push, "status": p3c_status, "bundle": p3c_colab}[a.command]()
    elif task() in ("p3", "p3b"):
        if a.smoke or a.command.startswith("judge-"):
            sys.exit("phases 3 and 3b: use SKP_SHARD=smoke for the smoke run; WildGuard runs inside each job")
        commands = {"p3": {"push": p3_push, "status": p3_status, "fetch": p3_fetch},
                    "p3b": {"push": p3b_push, "status": p3b_status, "fetch": p3b_fetch}}
        commands[task()][a.command]()
    elif task() == "stages":
        if a.smoke or a.command.startswith("judge-"):
            sys.exit("phase 2: use SKP_SHARD=smoke for the smoke run; WildGuard runs inside each phase-2 job")
        {"push": stages_push, "status": stages_status, "fetch": stages_fetch}[a.command]()
    elif a.command.startswith("judge-"):
        if a.smoke:
            sys.exit("--smoke has no meaning for the WildGuard commands")
        {"judge-push": judge_push, "judge-status": judge_status, "judge-fetch": judge_fetch}[a.command]()
    else:
        {"push": push, "status": status, "fetch": fetch}[a.command](a.smoke)
