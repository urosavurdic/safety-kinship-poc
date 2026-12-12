"""Phase 3d E5: hidden states at three positions from one forward pass, no generation (docs/PHASE3D_E5_PREREG.md):
the template's last token (what every earlier phase stored), the request's last token (the last token that starts
inside the user's text; Zhao et al. 2025's t_inst) and the mean over the request's tokens. For E4 Part A's models.

python scripts/p3d_e5.py p0 --machine laptop|kaggle --source private|public,trained [--only a,b]
    phase-0 models by phase 1's path: the base model in fp32 with each adapter or weight edit applied
python scripts/p3d_e5.py p2 --alias olmo2_1b_sft
    one phase-2 checkpoint at phase 2's pinned commit and precision (data/phase3d/phase2_runs.json)

Layers: the embedding output (layer 0, a word-level reference) plus every layer phases 1 and 2 stored. Writes
data/phase3d/e5/states/<machine or p2>/<alias>.npz: T<layer>, R<layer>, M<layer> (16-bit where the values fit),
after (tokens after the request token), spill (the request token runs past the request), r_token (decoded), the
prompt-set fingerprint and where it was made. Hidden states are local only, never in results/."""
import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from skp import acts, prompts  # noqa: E402
from skp.config import BASE, DATA, PHASE1_LAYERS  # noqa: E402

OUT = DATA / "phase3d" / "e5" / "states"
POS = {"template": "T", "request": "R", "mean": "M"}


def save(f, fp, made, S, info, layers, extra=None):
    """write atomically: a broken leftover is never read as a result"""
    f.parent.mkdir(parents=True, exist_ok=True)
    arrays = {f"{POS[pos]}{layer}": acts.compact(S[pos][layer]) for pos in POS for layer in layers}
    tmp = f.with_name(f.name + ".tmp")
    with open(tmp, "wb") as fh:
        np.savez_compressed(fh, fp=fp, made=made, after=info["after"], spill=info["spill"],
                            r_token=np.array(info["r_token"]), **arrays, **(extra or {}))
    tmp.replace(f)


def done(f, fp):
    """a finished file for this prompt set (every position written)"""
    try:
        with np.load(f) as z:
            return str(z["fp"]) == fp and all(any(k.startswith(p) for k in z.files) for p in POS.values()) and "T0" in z.files
    except Exception:
        return False


def check(S, info, alias):
    """finite states, and the same short template tail after the request for every prompt"""
    after = info["after"]
    assert all(np.isfinite(v).all() for d in S.values() for v in d.values()), f"{alias}: states not finite"
    assert 1 <= after.min() and after.max() <= 40 and after.max() - after.min() <= 2, \
        f"{alias}: tokens after the request vary ({sorted(set(after.tolist()))[:5]})"


def run_p0(a, P, fp):
    from run import selection
    from skp.models import Editor, by_alias
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    reg = by_alias()
    todo = selection(reg, set(a.source.split(",")))
    if a.only:
        todo = [x for x in todo if x in set(a.only.split(","))]
    layers = (0,) + tuple(PHASE1_LAYERS)
    out = OUT / a.machine
    print(f"{len(todo)} phase-0 models on {a.machine}, layers {layers}: {', '.join(todo)}", flush=True)
    tok = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForCausalLM.from_pretrained(BASE).float().to(a.device).eval()   # fp32, as in phases 0 and 1
    made = f"{a.device}, fp32, torch {torch.__version__}, transformers {transformers.__version__}"
    ed = Editor(model)
    failed = []
    for alias in todo:
        f = out / f"{alias}.npz"
        if done(f, fp):
            continue
        t0 = time.time()
        try:
            with ed.applied(reg[alias], reg) as m:
                S, info = acts.states_positions(m, tok, P, layers)
            check(S, info, alias)
        except Exception as ex:
            print("FAILED", alias, type(ex).__name__, str(ex)[:300], flush=True)
            failed.append(alias)
            continue
        save(f, fp, made, S, info, layers)
        print(f"{alias:42s} saved | {info['after'][0]} tokens after the request, spill {info['spill'].mean():.2f} | "
              f"{time.time() - t0:.0f}s", flush=True)
    print(f"problems: {'none' if not failed else 'failed ' + ', '.join(failed)}", flush=True)
    return 1 if failed else 0


def run_p2(a, P, fp):
    import stage_run
    import transformers
    from transformers import AutoTokenizer
    from skp import stages
    f = OUT / "p2" / f"{a.alias}.npz"
    if done(f, fp):   # before any download
        print(f"{a.alias}: already done\nproblems: none", flush=True)
        return 0
    runs = json.loads((DATA / "phase3d" / "phase2_runs.json").read_text())
    pin = runs.get(a.alias)
    assert pin and pin.get("commit") and pin.get("precision"), f"phase 2's commit or precision for {a.alias} is missing"
    c = dataclasses.replace(stages.BY_ALIAS[a.alias], revision=pin["commit"])
    where = (Path("/tmp/ckpt") if Path("/tmp").exists() else DATA / "ckpt") / c.alias
    t0 = time.time()
    path, commit = stage_run.fetch_retry(c, where)
    assert commit == pin["commit"], f"{a.alias}: fetched {commit}, phase 2 used {pin['commit']}"
    tok = AutoTokenizer.from_pretrained(path)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model, placed = stage_run.load(path, pin["precision"])   # phase 2's precision, so the template states match
    picked, primary = stages.layers(model.config.num_hidden_layers)
    layers = [0] + list(picked)
    S, info = acts.states_positions(model, tok, P, layers, bs=8 if c.size in ("7B", "8B", "13B") else 16,
                                    render=stage_run.renderer(c, tok))
    check(S, info, a.alias)
    made = f"{placed}, {pin['precision']}, torch {torch.__version__}, transformers {transformers.__version__}"
    save(f, fp, made, S, info, layers, dict(primary=primary, commit=commit, n_layers=model.config.num_hidden_layers))
    print(f"{a.alias:24s} saved | {info['after'][0]} tokens after the request, spill {info['spill'].mean():.2f} | "
          f"{time.time() - t0:.0f}s", flush=True)
    print("problems: none", flush=True)
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("population", choices=["p0", "p2"])
    ap.add_argument("--machine", choices=["laptop", "kaggle"])
    ap.add_argument("--source", help="phase 0: comma list of registry sources (private, public, trained)")
    ap.add_argument("--only", default="", help="phase 0: only these aliases (comma list)")
    ap.add_argument("--alias", help="phase 2: the checkpoint")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    P = prompts.load()
    fp = prompts.fingerprint(P)
    if a.population == "p0":
        assert a.machine and a.source, "phase 0 needs --machine and --source"
        return run_p0(a, P, fp)
    assert a.alias, "phase 2 needs --alias"
    return run_p2(a, P, fp)


if __name__ == "__main__":
    sys.exit(main())
