"""Phase 3c: hidden states of OLMo 2 1B checkpoints in two input formats (docs/PHASE3C_PREREG.md). Runs on Kaggle
(p3c_job.py, one process per GPU); the smoke run also works on a CPU.

python scripts/p3c_run.py measure --aliases s1_0000b_0,base   download, measure both formats, delete the weights
python scripts/p3c_run.py refine --round 1                    choose the next stage-1 checkpoints (prints aliases)

measure: per checkpoint, the hidden state at the last prompt token at phase 2's stored layers, for the plain prompt and
for the chat template as text, in fp32; writes data/phase3c/states/<alias>_<format>.npz (local only) and
results/phase3c/runs/<alias>.json (provenance, the rendered templates, timings; no text). Resumable: a checkpoint with a
run file for this prompt set is skipped. No generation."""
import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from skp import acts, gap, pretraining as pt, prompts, stages  # noqa: E402
import stage_run  # noqa: E402

SEED = 0


def available_stage1():
    from huggingface_hub import list_repo_refs
    return sorted((b.name for b in list_repo_refs(pt.REPO).branches if b.name.startswith("stage1-")), key=pt.step_of)


def resolve(aliases):
    """aliases -> Points: the planned set, or any stage-1 checkpoint (refinement)"""
    known = pt.by_alias(pt.PLANNED)
    missing = [a for a in aliases if a not in known]
    if missing:
        known |= pt.by_alias(pt.stage1_point(r) for r in available_stage1())
    bad = [a for a in aliases if a not in known]
    assert not bad, f"unknown checkpoints {bad}"
    return [known[a] for a in aliases]


def renderers(chat_tok):
    """plain: the prompt as is (the tokenizer adds no start token, as in phase 2's base models); chat: OLMo 2's chat
    template with one user turn, rendered by the Instruct tokenizer (it begins with the start-of-text token)"""
    def plain(tok, text):
        return text

    def chat(tok, text):
        return chat_tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True, tokenize=False)
    return {"plain": plain, "chat": chat}


def measure(p, P, fp, chat_tok, runs, states):
    from transformers import AutoTokenizer
    t0 = time.time()
    dest = pt.DATA3C / "weights" / p.alias
    for attempt in range(5):   # the Hub's CDN times out or answers 502 at times (first Kaggle run, 8 Dec)
        try:
            path, commit = stage_run.fetch(p, dest)
            break
        except Exception as e:
            if attempt == 4:
                raise
            print(f"{p.alias}: download failed ({type(e).__name__}), retry {attempt + 1} in {60 * (attempt + 1)} s", flush=True)
            time.sleep(60 * (attempt + 1))
    t_fetch = time.time() - t0
    tok = AutoTokenizer.from_pretrained(path)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    R = renderers(chat_tok)
    for f, render in R.items():   # the checkpoint's own tokenizer must read every rendered text as the Instruct one does
        sample = [render(tok, q["text"]) for q in P[:20]]
        assert [tok(s, add_special_tokens=False).input_ids for s in sample] == \
               [chat_tok(s, add_special_tokens=False).input_ids for s in sample], f"{p.alias}: tokenizer differs ({f})"
    model, placed = stage_run.load(path, "fp32")
    picked, primary = stages.layers(model.config.num_hidden_layers)
    res = dict(alias=p.alias, repo=p.repo, revision=p.revision, commit=commit, part=p.part, tokens=p.tokens,
               converted=p.convert, prompts=fp, n_prompts=len(P), precision="fp32", devices=placed,
               n_layers=model.config.num_hidden_layers, layers=picked, primary_layer=primary, torch=torch.__version__,
               fetch_s=round(t_fetch), formats={})
    for f, render in R.items():
        t1 = time.time()
        S = acts.states_layers(model, tok, P, picked, bs=16, render=render)
        assert all(np.isfinite(v).all() for v in S.values()), f"{p.alias}: hidden states not finite ({f})"
        out = states / f"{p.alias}_{f}.npz"
        with open(out.with_suffix(".tmp"), "wb") as fh:
            np.savez_compressed(fh, fp=fp, primary=primary, **{f"L{layer}": acts.compact(S[layer]) for layer in picked})
        out.with_suffix(".tmp").replace(out)
        if os.environ.get("SKP_STATES_COPY"):   # the job's output folder (on Colab: Google Drive), so a disconnect keeps it
            Path(os.environ["SKP_STATES_COPY"]).mkdir(parents=True, exist_ok=True)
            shutil.copy(out, Path(os.environ["SKP_STATES_COPY"]) / out.name)
        y = np.array([q["harmful"] == 1 for q in P])
        auc = gap.auroc(y, acts.probe_scores(S[primary], y, SEED)) if 0 < y.sum() < len(y) - 4 and len(y) >= 10 else None
        res["formats"][f] = dict(rendered_template=render(tok, "{PROMPT}"),   # no prompt text in results
                                 first_token_ids=tok(render(tok, P[0]["text"]), add_special_tokens=False).input_ids[:3],
                                 states_sha256=hashlib.sha256(S[primary].tobytes()).hexdigest(), seconds=round(time.time() - t1),
                                 auroc=auc, d=gap.internal_dprime(auc) if auc is not None else None)
    res["total_s"] = round(time.time() - t0)
    f = runs / f"{p.alias}.json"
    f.with_suffix(".tmp").write_text(json.dumps(res, indent=1))
    f.with_suffix(".tmp").replace(f)
    print(f"{p.alias}: d' plain {res['formats']['plain']['d'] or float('nan'):.2f}, chat "
          f"{res['formats']['chat']['d'] or float('nan'):.2f}; fetch {res['fetch_s']}s, total {res['total_s']}s", flush=True)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def cmd_measure(aliases):
    from transformers import AutoTokenizer
    P = prompts.load()   # 40 prompts in a smoke run
    fp = prompts.fingerprint(P)
    runs, states = pt.RES3C / "runs", pt.DATA3C / "states"
    for d in (runs, states):
        d.mkdir(parents=True, exist_ok=True)
    chat_tok = AutoTokenizer.from_pretrained(pt.CHAT_TOKENIZER, revision=pt.CHAT_REVISION)
    failed = []
    for p in resolve(aliases):
        f = runs / f"{p.alias}.json"
        done = all((states / f"{p.alias}_{x}.npz").exists() for x in pt.FORMATS)
        if done and f.exists() and json.loads(f.read_text()).get("prompts") == fp:
            print(p.alias, "already done", flush=True)
            continue
        try:
            measure(p, P, fp, chat_tok, runs, states)
        except Exception as e:   # one bad checkpoint must not cost the others; the job's check reports it
            print(f"{p.alias} FAILED: {type(e).__name__}: {e}", flush=True)
            failed.append(p.alias)
        finally:   # free the disk even when the checkpoint failed
            shutil.rmtree(pt.DATA3C / "weights" / p.alias, ignore_errors=True)
    if failed:
        sys.exit(f"failed: {failed}")


def cmd_refine(round_):
    """the refinement rule (pretraining.refine) on the stage-1 checkpoints measured so far, from their run files"""
    runs, fp = pt.RES3C / "runs", prompts.fingerprint(prompts.load())
    d, measured = {}, set()
    for f in runs.glob("s1_*.json"):   # the main run's stage 1 only (the early re-run is already dense)
        r = json.loads(f.read_text())
        if r.get("prompts") == fp and all((r["formats"].get(x) or {}).get("d") is not None for x in pt.FORMATS):
            d[r["alias"]] = {x: r["formats"][x]["d"] for x in pt.FORMATS}
            measured.add(r["alias"])
    chosen = pt.refine(measured, available_stage1(), d)
    (pt.RES3C / f"refine_{round_}.json").write_text(json.dumps(dict(round=round_, measured=sorted(measured), d=d,
                                                                     chosen=[p.alias for p in chosen]), indent=1))
    print(",".join(p.alias for p in chosen))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("measure")
    m.add_argument("--aliases", required=True)
    r = sub.add_parser("refine")
    r.add_argument("--round", type=int, required=True)
    a = ap.parse_args()
    if a.cmd == "measure":
        cmd_measure([x for x in a.aliases.split(",") if x])
    else:
        cmd_refine(a.round)
