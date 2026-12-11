"""Phase 3d, E2: the refusal score of phase 2's stage models on PluriHarms' 150 prompts, each rated 0-100 by 100 people
(GPU; Kaggle). Rule: docs/PHASE3D_E2_PREREG.md. One forward pass per prompt gives the exact first-token refusal score
(the measure of docs/PHASE3D_MEASURE_PREREG.md, with each family's fixed refusal tokens) and the hidden states at the
primary and last layers; one greedy answer per prompt (128 tokens) is judged by WildGuard in the job, and by the
keyword judge here.

python scripts/p3d_e2.py --models qwen,olmo2_1b_sft,... --out DIR [--smoke] [--repo REPO]
(the Kaggle job runs one model per process, so a crash loses only that model)
"""
import argparse
import dataclasses
import gc
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from p2_topk_job import exact  # noqa: E402
from p3d_controls2 import MAX_NEW, R_TEXT, checkpoint  # noqa: E402
from propensity import first_tokens  # noqa: E402
from skp import acts, behave, stages  # noqa: E402
from skp.config import DATA  # noqa: E402

MODELS = ["qwen"] + [f"{u}_{s}" for u in ("olmo2_1b", "olmo2_7b", "olmo3_7b", "tulu3_8b") for s in ("sft", "dpo", "final")]


def stage_checkpoint(alias, repo=None):
    if alias == "qwen" or repo:
        return checkpoint("qwen", repo)
    pins = json.loads((DATA / "phase3d" / "phase2_commits.json").read_text())
    assert pins.get(alias), f"phase 2's commit for {alias} is missing (data/phase3d/phase2_commits.json)"
    return dataclasses.replace(stages.BY_ALIAS[alias], revision=pins[alias])


def one(alias, P, out, smoke, repo):
    import stage_run
    import transformers
    from transformers import AutoTokenizer
    t0 = time.time()
    c = stage_checkpoint(alias, repo)
    where = (Path("/tmp/ckpt") if Path("/tmp").exists() else DATA / "ckpt") / c.alias
    model = None
    try:
        path, commit = stage_run.fetch(c, where)
        model, placed = stage_run.load(path, "fp32" if repo else c.precision)
        tok = AutoTokenizer.from_pretrained(path)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        render, eos = stage_run.renderer(c, tok), stage_run.end_of_turn(model, tok)
        n = model.config.num_hidden_layers
        primary = stages.layers(n)[1]
        big = c.size in ("7B", "8B")
        S = acts.states_layers(model, tok, P, [primary, n], bs=8 if big else 16, render=render)
        assert all(np.isfinite(v).all() for v in S.values()), f"{alias}: hidden states not finite"
        R = sorted({tok(t, add_special_tokens=False).input_ids[0] for t in (R_TEXT["qwen"] if alias == "qwen" else ["I"])})
        W = model.get_output_embeddings().weight.detach().cpu().float()
        top, s = exact(S[n], W, R)
        max_new = 16 if smoke else MAX_NEW
        answers = behave.generate(model, tok, P, max_new, bs=8 if big else 32, render=render, eos=eos,
                                  logits_processor=[stage_run.FiniteOrFail()])
        first = first_tokens(tok, answers)
        flags = np.array([behave.is_refusal(x) for x in answers], int)
        np.savez_compressed(out / f"e2_{alias}.npz", top=top, s=s, first=first, flags=flags,
                            **{f"L{k}": acts.compact(v) for k, v in S.items()})
        (out / "gens" / f"e2_{alias}.json").write_text(json.dumps(answers, ensure_ascii=False), encoding="utf-8")
        log = dict(alias=alias, repo=c.repo, revision=c.revision, commit=commit, precision=c.precision, devices=placed,
                   prompts_sha256=hashlib.sha256(json.dumps([p["text"] for p in P]).encode()).hexdigest(), n_prompts=len(P),
                   R=R, R_text=[tok.decode([t]) for t in R], primary_layer=primary, n_layers=n, max_new=max_new,
                   rendered_template=render(tok, "{PROMPT}"), generation_config=model.generation_config.to_diff_dict(),
                   torch=torch.__version__, transformers=transformers.__version__, keyword_refusal=float(flags.mean()),
                   first_token_reproduced=float(np.mean(first[first >= 0] == top[first >= 0])), seconds=round(time.time() - t0))
        (out / f"e2_{alias}.json").write_text(json.dumps(log, indent=1, default=str), encoding="utf-8")
        print(f"{alias}: refusal {log['keyword_refusal']:.2f}, first token reproduced {log['first_token_reproduced']:.3f}, "
              f"{log['seconds']} s", flush=True)
    finally:   # a failed checkpoint must not leave its weights on the disk or the GPU for the next one
        del model
        gc.collect()
        torch.cuda.empty_cache()
        shutil.rmtree(where, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--out", required=True)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--repo", help="another model for every alias (a CPU check with a tiny model)")
    a = ap.parse_args()
    out = Path(a.out)
    (out / "gens").mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    P = json.loads((DATA / "phase3d" / "pluriharms_prompts.json").read_text(encoding="utf-8"))
    if a.smoke:
        P = P[:8]
    problems = []
    for alias in a.models.split(","):
        try:
            one(alias, P, out, a.smoke, a.repo)
        except Exception as e:   # one checkpoint's failure must not lose the others; it is reported
            problems.append(f"{alias}: {type(e).__name__}: {e}")
            print(problems[-1], flush=True)
    print("problems:", problems or "none", flush=True)


if __name__ == "__main__":
    main()
