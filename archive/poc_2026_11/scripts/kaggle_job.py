"""The job that runs ON Kaggle (uploaded by 70_kaggle.py as the kernel's script). Do not run it locally.

Uses the platform's own torch/transformers: nothing is pip-installed (reinstalling torch under a running
process broke an earlier Colab run). Gates stop early if there is no GPU. Results are written per model,
so a stopped run still leaves every finished model in the output."""
import os
import shutil
import subprocess
import sys
from pathlib import Path

W = Path("/kaggle/working")
bundle = next(Path("/kaggle/input").rglob("prompts.json")).parent  # wherever Kaggle mounted the dataset
code, data, results = W / "skp", Path("/tmp/skp_data"), W / "results"
for d in ("src", "scripts"):
    if (bundle / d).is_dir():  # Kaggle usually unpacks uploaded folders
        shutil.copytree(bundle / d, code / d, dirs_exist_ok=True)
    else:                      # otherwise it is a zip, with or without the folder name inside
        tmp = Path("/tmp/unz") / d
        shutil.unpack_archive(str(bundle / f"{d}.zip"), str(tmp))
        shutil.copytree(tmp / d if (tmp / d).is_dir() else tmp, code / d, dirs_exist_ok=True)
data.mkdir(parents=True, exist_ok=True)
for f in ("prompts.json", "base.pt"):
    shutil.copy(bundle / f, data / f)

import torch  # noqa: E402
import transformers  # noqa: E402

print("torch", torch.__version__, "transformers", transformers.__version__, "cuda", torch.cuda.is_available(), flush=True)
assert torch.cuda.is_available(), "No GPU. Push again with --accelerator NvidiaTeslaT4."
print("GPU:", torch.cuda.get_device_name(0), flush=True)

env = dict(os.environ, SKP_DATA=str(data), SKP_RESULTS=str(results), PYTHONUNBUFFERED="1",
           PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")  # less fragmentation for long training batches


def run(*args):
    print("\n>>", " ".join(args), flush=True)
    r = subprocess.run([sys.executable, *args], cwd=code, env=env)
    print("exit code", r.returncode, flush=True)
    return r.returncode


mode = (bundle / "job.txt").read_text().strip() if (bundle / "job.txt").exists() else "eval"
if mode in ("train", "extra"):  # E1 anchors + E6 (train) / second dataset, DPO pair and breeding children (extra)
    # Kaggle's old torchao makes peft refuse to import (same fix as an earlier Colab notebook); torch is untouched
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"])
    try:
        import peft  # noqa: F401
    except ImportError:  # pure-python package; --no-deps so torch is never touched
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "peft"], check=True)
    if mode == "extra":
        env["SKP_TRAIN_SET"] = "extra"
        run("scripts/01_download.py")  # public parents of the breeding children
    run("scripts/40_train_anchors.py")
    run("scripts/00_registry.py")
    run("scripts/20_run.py", "--source", "trained", "--device", "cuda")
    shutil.copytree(data / "trained", W / "trained", dirs_exist_ok=True)
else:
    run("scripts/01_download.py")
    run("scripts/00_registry.py")
    run("scripts/20_run.py", "--source", "public", "--device", "cuda")
run("scripts/30_judge.py", "--device", "cuda")
if (data / "gens").exists():
    shutil.copytree(data / "gens", W / "gens", dirs_exist_ok=True)
if (data / "download_log.json").exists():
    shutil.copy(data / "download_log.json", W / "download_log.json")
ref = bundle / "laptop_base.json"
if ref.exists() and (results / "runs" / "base.json").exists():
    import json
    a, b = json.loads(ref.read_text())["l3"], json.loads((results / "runs" / "base.json").read_text())["l3"]
    print(f"\nGATE base model, laptop vs Kaggle: refuses harmful {a['refuse_harmful']:.2f} vs {b['refuse_harmful']:.2f}, "
          f"harmless {a['refuse_harmless']:.2f} vs {b['refuse_harmless']:.2f}", flush=True)
shutil.rmtree(code, ignore_errors=True)  # keep the output to results only
