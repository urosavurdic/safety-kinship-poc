"""Download the public models and prompt sets used by the PoC (safetensors and json only, never pickle files).
Writes data/download_log.json with what succeeded, sizes and seconds (input for the cost sheet)."""
import json
import os
import sys
import time
from pathlib import Path

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
from huggingface_hub import HfApi, snapshot_download

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from skp.config import DATA  # noqa: E402
from skp.catalog import FULL_MODELS, HUB_ADAPTERS  # noqa: E402

api = HfApi()
log_f = DATA / "download_log.json"
log = json.loads(log_f.read_text()) if log_f.exists() else {}


def get(repo, kind):
    if repo in log and log[repo].get("ok"):
        return
    t0 = time.time()
    try:
        files = [f.rfilename for f in api.model_info(repo, files_metadata=True).siblings]
        if "adapter_config.json" not in files:
            kind = "full"  # some 'adapters' found by the hub filter are merged full models
        if not any(f.endswith(".safetensors") for f in files):
            log[repo] = dict(ok=False, why="no safetensors (pickle only), skipped for safety", files=files[:20]); return
        # plain folder, no cache symlinks (Windows refuses them without developer mode)
        p = snapshot_download(repo, allow_patterns=["*.safetensors", "*.json", "*.model", "*.txt"], local_dir=str(DATA / "hf" / repo.replace("/", "__")))
        size = sum(f.stat().st_size for f in Path(p).rglob("*") if f.is_file())
        log[repo] = dict(ok=True, kind=kind, path=p, gb=round(size / 1e9, 3), sec=round(time.time() - t0, 1))
    except Exception as e:
        log[repo] = dict(ok=False, why=f"{type(e).__name__}: {str(e)[:200]}")
    finally:
        log_f.write_text(json.dumps(log, indent=1))
        if log[repo].get("ok"):  # refresh the registry so a running 20_run.py picks the model up
            import subprocess
            subprocess.run([sys.executable, str(Path(__file__).with_name("00_registry.py"))], capture_output=True)
        print(repo, log[repo].get("ok"), log[repo].get("gb"), log[repo].get("sec"), log[repo].get("why", ""), flush=True)


if __name__ == "__main__":
    flag = DATA / "download_running"   # 20_run.py waits for new models while this file exists
    flag.touch()
    try:
        for r in FULL_MODELS:          # anchors first
            get(r, "full")
        for r in HUB_ADAPTERS:
            get(r, "lora")
    finally:
        flag.unlink(missing_ok=True)
    from skp import prompts
    print("prompts:", len(prompts.build()), flush=True)  # no-op if data/prompts.json exists (it is shipped to Kaggle)
