"""Download the public models (safetensors and json only, never pickle files) into data/hf.
Writes data/download_log.json with what succeeded, sizes and seconds. Already-downloaded models are skipped.

python scripts/download.py"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from skp.catalog import FULL_MODELS, HUB_ADAPTERS  # noqa: E402
from skp.config import DATA, SMOKE  # noqa: E402

LOG = DATA / "download_log.json"


def get(api, repo, log):
    from huggingface_hub import snapshot_download
    if log.get(repo, {}).get("ok"):
        return
    t0 = time.time()
    try:
        files = [f.rfilename for f in api.model_info(repo).siblings]
        if not any(f.endswith(".safetensors") for f in files):
            log[repo] = dict(ok=False, why="no safetensors (pickle only), skipped for safety")
            return
        # a plain folder, no cache symlinks (Windows refuses them without developer mode)
        p = snapshot_download(repo, allow_patterns=["*.safetensors", "*.json", "*.model", "*.txt"], local_dir=str(DATA / "hf" / repo.replace("/", "__")))
        gb = sum(f.stat().st_size for f in Path(p).rglob("*") if f.is_file()) / 1e9
        log[repo] = dict(ok=True, path=p, gb=round(gb, 3), sec=round(time.time() - t0, 1))
    except Exception as e:
        log[repo] = dict(ok=False, why=f"{type(e).__name__}: {str(e)[:200]}")
    finally:
        LOG.write_text(json.dumps(log, indent=1))
        print(repo, log[repo].get("ok"), log[repo].get("gb", ""), log[repo].get("why", ""), flush=True)


def main():
    from huggingface_hub import HfApi
    api, log = HfApi(), json.loads(LOG.read_text()) if LOG.exists() else {}
    repos = FULL_MODELS[:1] + HUB_ADAPTERS[1:2] if SMOKE else FULL_MODELS + HUB_ADAPTERS
    for r in repos:
        get(api, r, log)


if __name__ == "__main__":
    main()
