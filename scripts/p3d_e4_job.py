"""Phase 3d, E4 on Kaggle (T4 x2): docs/PHASE3D_E4_PREREG.md. The group comes from e4_group.txt in the bundle:
- pilot: the knob pilot on validation prompts only (Qwen on GPU 0 and OLMo 2 1B SFT on GPU 1, then Tülu 3 8B on both);
  keyword judge, no WildGuard. Outputs in /kaggle/working/p3d_e4_pilot/.
- t: Tülu 3 8B final on both GPUs; s: Qwen2.5-1.5B-Instruct on GPU 0 and OLMo 2 1B SFT on GPU 1, in parallel.
  Each: smoke run (every setting, full-length answers; stop unless clean) -> Part B -> WildGuard on Part B (split over
  both GPUs) -> Part C -> WildGuard on Part C. Outputs in /kaggle/working/p3d_e4/ (answers stay local after the fetch).
Time guard (Kaggle stops a session at 12 h, and a killed session most likely loses its output): Part B is stopped at
8.5 h, Part C's sampling adds no pass after 10 h, and every judge is stopped at 11.5 h; whatever was saved by then
(each setting and each sample pass is written as it ends) is judged and reported, and a skipped step is a problem."""
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

START = time.time()
HOUR = 3600
DEADLINE = {"b": START + 8.5 * HOUR, "c": START + 10 * HOUR, "judge": START + 11.5 * HOUR, "pilot": START + 11 * HOUR}

W, INPUT = Path("/kaggle/working"), Path("/kaggle/input")
bundle = next(INPUT.rglob("e4_group.txt")).parent
GROUP = (bundle / "e4_group.txt").read_text().strip()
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
SLOTS = {"pilot": [[("qwen", "0"), ("olmo", "1")], [("tulu", "0,1")]], "t": [[("tulu", "0,1")]],
         "s": [[("qwen", "0"), ("olmo", "1")]]}[GROUP]


def wait_until(p, deadline):
    """wait for a process; kill it at the deadline; True if it was killed"""
    try:
        p.wait(timeout=max(1, deadline - time.time()))
        return False
    except subprocess.TimeoutExpired:
        p.kill()
        p.wait()
        return True


def run(part, out, smoke=False):
    """every model of the group for one part, in parallel slots; the models that did not end cleanly. Part C gets its
    sampling deadline, so it stops adding passes in time and keeps those already written"""
    bad = []
    deadline = DEADLINE[part] + (0 if part != "c" else 1.5 * HOUR)   # Part C itself stops adding passes at DEADLINE["c"]
    for slot in SLOTS:
        procs = []
        for m, gpus in slot:
            log = open(out.parent / f"{out.name}_{part}{'_smoke' if smoke else ''}_{m}.log", "w")
            cmd = [sys.executable, str(code / "scripts" / "p3d_e4.py"), "--model", m, "--part", part, "--out", str(out)]
            cmd += (["--smoke"] if smoke else []) + (["--deadline", str(DEADLINE["c"])] if part == "c" else [])
            procs.append((m, subprocess.Popen(cmd, env=dict(env, CUDA_VISIBLE_DEVICES=gpus), stdout=log,
                                              stderr=subprocess.STDOUT), log))
        for m, p, log in procs:
            if wait_until(p, deadline):
                print(f"{m} {part}: stopped at the time guard", flush=True)
            log.close()
            text = Path(log.name).read_text(errors="replace")
            print(f"--- {m} {part} ({'smoke' if smoke else 'full'}), exit {p.returncode} ---\n" + "\n".join(text.splitlines()[-12:]), flush=True)
            if p.returncode or "problems: none" not in text:
                bad.append(m)
    return bad


def judge(folders, out_stem, prompts_file=None):
    """WildGuard over every answer file in folders, the files split over the two GPUs; one merged JSON"""
    files = sorted(f for d in folders if d.is_dir() for f in d.glob("*.json"))
    if not files:
        return [f"{out_stem}: nothing to judge"]
    procs = []
    for k in range(2):
        part = W / f"_wg_{out_stem}_{k}"
        part.mkdir(exist_ok=True)
        for f in files[k::2]:
            shutil.copy(f, part / f.name)
        cmd = [sys.executable, str(code / "scripts" / "wildguard_job.py"), "--gens", str(part),
               "--out", str(W / f"_wg_{out_stem}_{k}.json"), "--token-dir", str(bundle)] + (["--prompts", str(prompts_file)] if prompts_file else [])
        procs.append(subprocess.Popen(cmd, env=dict(env, CUDA_VISIBLE_DEVICES=str(k))))
    problems = [f"{out_stem} WildGuard {k} stopped at the time guard" for k, p in enumerate(procs) if wait_until(p, DEADLINE["judge"])]
    problems += [f"{out_stem} WildGuard {k} exit {p.returncode}" for k, p in enumerate(procs) if p.returncode]
    merged = {}
    for k in range(2):
        f = W / f"_wg_{out_stem}_{k}.json"
        if f.exists():
            merged.update(json.loads(f.read_text()))
        shutil.rmtree(W / f"_wg_{out_stem}_{k}", ignore_errors=True)
    (OUT / f"{out_stem}.json").write_text(json.dumps(merged))
    missing = sorted({f.stem for f in files} - set(merged))
    return problems + ([f"{out_stem}: not judged {missing}"] if missing else [])


problems = []
if GROUP == "pilot":
    OUT = W / "p3d_e4_pilot"
    OUT.mkdir(parents=True, exist_ok=True)
    bad = run("pilot", OUT)
    if bad:
        problems.append(f"pilot failed for {bad}")
else:
    OUT = W / "p3d_e4"
    OUT.mkdir(parents=True, exist_ok=True)
    smoke = W / "p3d_e4_smoke"
    bad = run("b", smoke, True) + run("c", smoke, True)
    if bad:
        problems.append(f"smoke failed for {sorted(set(bad))}")
    else:
        # WildGuard downloaded once, before two processes would fetch it into a cold cache at the same moment
        r = subprocess.run([sys.executable, "-c", "import sys; from pathlib import Path; sys.path.insert(0, sys.argv[1]); "
                            "import wildguard_job as w; from huggingface_hub import snapshot_download; "
                            "snapshot_download(w.MODEL, token=w.hf_token(Path(sys.argv[2])), "
                            "allow_patterns=['*.json', '*.safetensors', 'tokenizer*', '*.model'])",
                            str(code / "scripts"), str(bundle)], env=env)
        if r.returncode:
            problems.append(f"WildGuard download exit {r.returncode}")
        bad = run("b", OUT)
        if bad:
            problems.append(f"Part B failed for {bad}")
        problems += judge([OUT / "gens"], f"wildguard_b_{GROUP}")
        if time.time() > DEADLINE["c"] - 0.5 * HOUR:
            problems.append("Part C skipped: too little time left")
        else:
            bad = run("c", OUT)
            if bad:
                problems.append(f"Part C failed for {bad}")
            for m in [m for slot in SLOTS for m, _ in slot]:
                lg = OUT / f"e4_{m}_c.json"
                if lg.exists() and json.loads(lg.read_text()).get("stopped_for_time"):
                    problems.append(f"Part C for {m}: stopped early for time ({json.loads(lg.read_text())['n_samples_done']} passes)")
        models = [m for slot in SLOTS for m, _ in slot]
        pf = [OUT / f"sample_prompts_{m}.json" for m in models if (OUT / f"sample_prompts_{m}.json").exists()]
        if pf and len({f.read_bytes() for f in pf}) > 1:
            problems.append("Part C prompt files differ between models")
        problems += judge([OUT / f"gens_c_{m}" for m in models], f"wildguard_c_{GROUP}", pf[0] if pf else None)
for f in W.rglob("hf_token.txt"):
    f.unlink()
print("problems:", problems or "none")
if problems:
    sys.exit(1)   # Kaggle then shows the run as failed, and nothing fetches it as if complete
