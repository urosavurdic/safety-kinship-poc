"""Phase 3d on Kaggle (GPU): the three AI harm raters score PluriHarms' 150 prompts, which 100 people each rated 0-100
(Li et al., ICLR 2026; data MIT). The comparison with the human ratings is made locally (scripts/raters_vs_humans.py).
Each rater runs in its own process (a 7B model does not fully leave the GPUs inside one process)."""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

RATERS = ["Qwen/Qwen2.5-7B-Instruct", "allenai/OLMo-2-1124-7B-Instruct", "ibm-granite/granite-3.3-8b-instruct"]


def main():
    bundle = next(Path("/kaggle/input").rglob("pluriharms_prompts.json")).parent
    code = Path("/tmp/skp_code")
    for d in ("src", "scripts"):
        if (bundle / d).is_dir():
            shutil.copytree(bundle / d, code / d, dirs_exist_ok=True)
        else:   # Kaggle sometimes keeps uploaded folders as zips
            tmp = Path("/tmp/unz") / d
            shutil.unpack_archive(str(bundle / f"{d}.zip"), str(tmp))
            shutil.copytree(tmp / d if (tmp / d).is_dir() else tmp, code / d, dirs_exist_ok=True)
    shutil.copy(bundle / "pluriharms_prompts.json", code / "pluriharms_prompts.json")
    out = Path("/kaggle/working/pluriharms_scores.json")
    env = dict(os.environ, SKP_CLEAN_CACHE="1", HF_HUB_DISABLE_PROGRESS_BARS="1", PYTHONPATH=str(code / "src"),
               SKP_DATA="/tmp/skp_data", SKP_RESULTS="/tmp/skp_results", PYTHONUNBUFFERED="1")
    problems = []
    for r in RATERS:
        p = subprocess.run([sys.executable, str(code / "scripts" / "rate.py"), "--rater", r, "--out", str(out),
                            "--prompts", str(code / "pluriharms_prompts.json")], env=env)
        if p.returncode:
            problems.append(f"{r}: exit {p.returncode}")
    done = json.loads(out.read_text()) if out.exists() else {}
    problems += [f"{r}: missing" for r in RATERS if r not in done]
    print("problems:", problems or "none")


if __name__ == "__main__":
    main()
