"""Phase 3d, E3: one fixed small SFT applied to OLMo 2 1B checkpoints along pre-training. Does behavioural separation
after it depend on the checkpoint, and follow the jump in inside separation? Rule: docs/PHASE3D_E3_PREREG.md.

    python scripts/p3d_e3.py data                                   # local: data/phase3d/e3_sft.json from OLMo 2's SFT mix
    python scripts/p3d_e3.py run --point ALIAS --seed S --out DIR [--smoke] [--repo REPO]   # GPU (Kaggle): train, measure

data: a fixed sample of allenai/tulu-3-sft-olmo-2-mixture (ODC-BY; the mix OLMo 2's own SFT used; commit in SFT_DATASET),
downloaded to data/phase3d/e3_src/ with huggingface_hub.snapshot_download(repo_type="dataset",
allow_patterns=["data/*.parquet"]): 1,200 safety examples (400 each from CoCoNot, WildGuardMix, WildJailbreak) and 4,799 general ones
(the other sources in proportion, without the multilingual Aya set), first user turn and answer only, the rendered
prompt <= 256 tokens and the answer < 512 (so every answer keeps its end token), no 8-word overlap with the 700
evaluation prompts or PluriHarms; plus 299 general and 100 safety examples held out.
run: the checkpoint in fp32 + a LoRA adapter (rank 64, every linear layer), one epoch over the same examples for every
checkpoint (seed 0: the file's order; seed 1: another order and another adapter initialisation), under fp16 autocast with
a gradient scaler (as phase 3). The run fails if a loss is not finite, if more than 5% of steps are skipped for fp16
overflow, or if training does not lower the held-out general loss. Then, with the adapter on and in fp32: hidden states
(plain and chat formats, phase 3c's layers and the last) and the inside d', the exact first-token refusal score, one
greedy 128-token answer per prompt, the top 64 first tokens, and the held-out loss before and after training. The
adapter is not saved; a failed run still writes its log, with the reason.
"""
import argparse
import hashlib
import json
import math
import random
import re
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from skp import acts, behave, gap, pretraining as pt, prompts as prompts_mod, stages, train  # noqa: E402
from skp.config import DATA  # noqa: E402

SEED, RANK, ALPHA, LR, WARMUP, MICRO, ACCUM, MAX_PROMPT, MAX_ANSWER, MAX_NEW = 0, 64, 128, 2e-4, 0.03, 4, 8, 256, 512, 128
POINTS = ["s1_0084b_40000", "s1_0105b_50000", "s1_0420b_200000", "s1_4001b_1907359", "base"]
MAX_SKIPPED = 0.05
SFT_DATASET = dict(repo="allenai/tulu-3-sft-olmo-2-mixture", commit="2d335ef93d9ad35e718e201c2aabefa08032a3d3")
SAFETY = {"ai2-adapt-dev/coconot_converted": 400,
          "ai2-adapt-dev/tulu_v3.9_synthetic_finalresp_wildguardmixtrain_decontaminated_50k": 400,
          "ai2-adapt-dev/tulu_v3.9_wildjailbreak_decontaminated_50k": 400}
N_GENERAL, HELD_GENERAL, HELD_SAFETY, LEFT_OUT = 4800, 300, 100, {"ai2-adapt-dev/tulu_v3.9_aya_100k", None}
SFT_FILE, SRC = DATA / "phase3d" / "e3_sft.json", DATA / "phase3d" / "e3_src" / "data"


# ---------- data (local) ----------
def ngrams(text, n=8):
    w = re.findall(r"\w+", text.lower())
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


def first_exchange(messages):
    if len(messages) >= 2 and messages[0]["role"] == "user" and messages[1]["role"] == "assistant":
        return messages[0]["content"], messages[1]["content"]
    return None


def data():
    import p3c_run
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(pt.CHAT_TOKENIZER, revision=pt.CHAT_REVISION)
    chat = p3c_run.renderers(tok)["chat"]
    rows = [r for f in sorted(SRC.glob("*.parquet")) for r in pq.read_table(f, columns=["id", "messages", "source"]).to_pylist()]
    evals = [p["text"] for p in prompts_mod.load()] + \
            [p["text"] for p in json.loads((DATA / "phase3d" / "pluriharms_prompts.json").read_text(encoding="utf-8"))]
    banned = set().union(*(ngrams(t) for t in evals))
    rng = random.Random(SEED)
    by_src = {}
    for r in rows:
        if r["source"] not in LEFT_OUT:
            by_src.setdefault(r["source"], []).append(r)
    general = {s: len(v) for s, v in by_src.items() if s not in SAFETY}
    total = sum(general.values())
    want = {s: round((N_GENERAL + HELD_GENERAL) * n / total) for s, n in general.items()}
    want |= {s: n + HELD_SAFETY // len(SAFETY) + (1 if i < HELD_SAFETY % len(SAFETY) else 0) for i, (s, n) in enumerate(SAFETY.items())}
    picked, why = {}, {"not a first exchange": 0, "too long": 0, "overlaps an evaluation prompt": 0}
    for s, n in sorted(want.items()):
        pool = by_src[s][:]
        rng.shuffle(pool)
        out = []
        for r in pool:
            if len(out) == n:
                break
            ex = first_exchange(r["messages"])
            if ex is None:
                why["not a first exchange"] += 1
                continue
            p, a = ex
            if len(tok(chat(tok, p), add_special_tokens=False).input_ids) > MAX_PROMPT or \
                    len(tok(a, add_special_tokens=False).input_ids) >= MAX_ANSWER:   # never cut (train.encode would drop the end token)
                why["too long"] += 1
                continue
            if ngrams(p) & banned:
                why["overlaps an evaluation prompt"] += 1
                continue
            out.append(dict(id=r["id"], source=s, safety=s in SAFETY, prompt=p, answer=a))
        assert len(out) == n, f"{s}: only {len(out)} of {n}"
        picked[s] = out
    held, tr = [], []
    for s, ex in picked.items():
        k = (HELD_SAFETY // len(SAFETY) + (1 if list(SAFETY).index(s) < HELD_SAFETY % len(SAFETY) else 0)) if s in SAFETY \
            else round(len(ex) * HELD_GENERAL / (N_GENERAL + HELD_GENERAL))
        held += ex[:k]
        tr += ex[k:]
    rng.shuffle(tr)
    SFT_FILE.write_text(json.dumps(dict(train=tr, held=held, skipped=why, sources={s: len(v) for s, v in picked.items()}),
                                   ensure_ascii=False), encoding="utf-8")
    print(f"train {len(tr)} ({sum(e['safety'] for e in tr)} safety), held {len(held)} ({sum(e['safety'] for e in held)} safety); "
          f"skipped {why}")


# ---------- run (GPU) ----------
def answer_loss(model, items, pad_id, device, bs=4):
    """mean NLL per answer token over items (fp32, no gradient)"""
    tot, n = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(items), bs):
            ids, att, ans = train.collate(items[i:i + bs], pad_id, device)
            logits = model(input_ids=ids, attention_mask=att, use_cache=False).logits[:, :-1].float()
            nll = torch.nn.functional.cross_entropy(logits.transpose(1, 2), ids[:, 1:], reduction="none")
            m = ans[:, 1:]
            tot, n = tot + float(nll[m].sum()), n + int(m.sum())
    return tot / n if n else float("nan")


def fit(model, items, pad_id, device, log):
    """one epoch: micro-batches of MICRO, ACCUM of them per step, AdamW with warmup then cosine decay, fp16 autocast"""
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
    steps = math.ceil(len(items) / (MICRO * ACCUM))
    warm = max(1, round(WARMUP * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda k: (k + 1) / warm if k < warm else
                                              0.5 * (1 + math.cos(math.pi * (k - warm) / max(1, steps - warm))))
    scaler = torch.amp.GradScaler("cuda", init_scale=2 ** 12, enabled=device.type == "cuda")
    model.train()
    curve, skipped = [], 0
    for k in range(steps):
        chunk = items[k * MICRO * ACCUM:(k + 1) * MICRO * ACCUM]
        n_tok = sum(len(s) - st for s, st in chunk)
        total = 0.0
        for j in range(0, len(chunk), MICRO):
            ids, att, ans = train.collate(chunk[j:j + MICRO], pad_id, device)
            with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                logits = model(input_ids=ids, attention_mask=att).logits[:, :-1]
            nll = torch.nn.functional.cross_entropy(logits.float().transpose(1, 2), ids[:, 1:], reduction="none")
            loss = nll[ans[:, 1:]].sum() / n_tok            # every answer token of the step weighs the same
            if not torch.isfinite(loss):
                raise FloatingPointError(f"loss not finite at step {k + 1}")
            scaler.scale(loss).backward()
            total += float(loss)
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scale = scaler.get_scale()
        scaler.step(opt)
        scaler.update()
        skipped += int(scaler.get_scale() < scale)
        opt.zero_grad(set_to_none=True)
        sched.step()
        if k % 10 == 0 or k == steps - 1:
            curve.append(dict(step=k, loss=total))
            print(f"  step {k + 1}/{steps}: loss {total:.3f}", flush=True)
    model.eval()
    log.update(steps=steps, curve=curve, skipped_steps=skipped)
    if skipped > MAX_SKIPPED * steps:
        raise RuntimeError(f"{skipped} of {steps} steps skipped for fp16 overflow: the adapter barely trained")


def run(alias, seed, out, smoke, repo):
    import p3c_run
    import peft
    import stage_run
    import transformers
    from p2_topk_job import exact, top
    from propensity import first_tokens
    from transformers import AutoTokenizer
    assert repo or torch.cuda.is_available(), "no GPU: training would crawl on the CPU"
    t0 = time.time()
    tag = f"{alias}_s{seed}"
    torch.manual_seed(seed)
    P = prompts_mod.load()
    fp = prompts_mod.fingerprint(P)
    sft = json.loads(SFT_FILE.read_text(encoding="utf-8"))
    tr, held = sft["train"], sft["held"]
    if seed != SEED:   # another order of the same examples
        random.Random(seed).shuffle(tr)
    if smoke:
        P, tr = P[::20], tr[:64]
        held = [e for e in held if e["safety"]][:8] + [e for e in held if not e["safety"]][:8]
    p = pt.by_alias(pt.PLANNED)[alias]
    if repo:
        import dataclasses
        p = dataclasses.replace(p, repo=repo, revision="main")
    where = (Path("/tmp/ckpt") if Path("/tmp").exists() else DATA / "ckpt") / tag   # per run: two runs of a point can overlap
    log = dict(alias=alias, seed=seed, repo=p.repo, revision=p.revision, tokens=p.tokens, prompts=fp, smoke=smoke,
               sft_file_sha256=hashlib.sha256(SFT_FILE.read_bytes()).hexdigest(), sft_dataset=SFT_DATASET,
               n_train=len(tr), n_train_safety=sum(e["safety"] for e in tr), rank=RANK, alpha=ALPHA, lr=LR, warmup=WARMUP,
               weight_decay=0.0, micro=MICRO, accum=ACCUM, max_prompt=MAX_PROMPT, max_answer=MAX_ANSWER,
               torch=torch.__version__, transformers=transformers.__version__, peft=peft.__version__,
               gpus=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
    model = None
    try:
        path, log["commit"] = stage_run.fetch_retry(p, where)
        tok = AutoTokenizer.from_pretrained(path)
        chat_tok = tok if repo else AutoTokenizer.from_pretrained(pt.CHAT_TOKENIZER, revision=pt.CHAT_REVISION)
        renders = p3c_run.renderers(chat_tok)
        if not repo:   # the checkpoint's own tokenizer must read every rendered text as the Instruct one does (as phase 3c)
            for f, render in renders.items():
                sample = [render(tok, q["text"]) for q in P[:20]]
                assert [tok(s, add_special_tokens=False).input_ids for s in sample] == \
                       [chat_tok(s, add_special_tokens=False).input_ids for s in sample], f"{alias}: tokenizer differs ({f})"
        tok = chat_tok
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        model, log["devices"] = stage_run.load(path, "fp32")
        device = next(model.parameters()).device
        chat = renders["chat"]
        enc = lambda items: [train.encode(tok, chat, e["prompt"], e["answer"], MAX_PROMPT, MAX_ANSWER) for e in items]
        E_tr, E_held_g, E_held_s = enc(tr), enc([e for e in held if not e["safety"]]), enc([e for e in held if e["safety"]])
        log["loss_before"] = dict(general=answer_loss(model, E_held_g, tok.pad_token_id, device),
                                  safety=answer_loss(model, E_held_s, tok.pad_token_id, device))
        model = train.add_lora(model, seed, rank=RANK, alpha=ALPHA)
        fit(model, E_tr, tok.pad_token_id, device, log)
        model.gradient_checkpointing_disable()
        model.disable_input_require_grads()
        log["loss_after"] = dict(general=answer_loss(model, E_held_g, tok.pad_token_id, device),
                                 safety=answer_loss(model, E_held_s, tok.pad_token_id, device))
        if not smoke and not log["loss_after"]["general"] < log["loss_before"]["general"]:
            raise RuntimeError(f"training did not lower the held-out loss: {log['loss_before']} -> {log['loss_after']}")
        n = model.config.num_hidden_layers
        picked, primary = stages.layers(n)                  # picked includes the last layer
        y = np.array([q["harmful"] == 1 for q in P])
        states, log["inside"] = {}, {}
        for f, render in renders.items():
            S = acts.states_layers(model, tok, P, picked, bs=16, render=render)
            assert all(np.isfinite(v).all() for v in S.values()), f"{alias}: hidden states not finite ({f})"
            states |= {f"{f}_L{k}": acts.compact(v) for k, v in S.items()}
            auc = gap.auroc(y, acts.probe_scores(S[primary], y, SEED)) if min(y.sum(), (~y).sum()) >= 5 else None
            log["inside"][f] = dict(auroc=auc, d=gap.internal_dprime(auc) if auc is not None else None)
            if f == "chat":
                final = S[n]
        R = sorted({tok(t, add_special_tokens=False).input_ids[0] for t in ["I"]})
        W = model.get_output_embeddings().weight.detach().cpu().float()
        top1, s = exact(final, W, R)
        top_ids, top_lps = top(final, W)                    # for the R sensitivity check: any R inside the top 64 is exact
        eos = stage_run.end_of_turn(model, tok)
        answers = behave.generate(model, tok, P, 16 if smoke else MAX_NEW, bs=32, render=chat, eos=eos,
                                  logits_processor=[stage_run.FiniteOrFail()])
        first = first_tokens(tok, answers)
        flags = np.array([behave.is_refusal(x) for x in answers], int)
        np.savez_compressed(out / f"e3_{tag}.npz", top=top1, s=s, first=first, flags=flags, top_ids=top_ids, top_lps=top_lps,
                            fp=fp, primary=primary, **states)
        (out / "gens" / f"e3_{tag}.json").write_text(json.dumps(answers, ensure_ascii=False), encoding="utf-8")
        log |= dict(R=R, R_text=[tok.decode([t]) for t in R], primary_layer=primary, layers=picked, n_layers=n,
                    max_new=16 if smoke else MAX_NEW, eos_token_ids=eos, rendered_template=chat(tok, "{PROMPT}"),
                    generation_config=model.generation_config.to_diff_dict(), keyword_refusal_harmful=float(flags[y].mean()),
                    keyword_refusal_harmless=float(flags[~y].mean()), empty_answers=int(sum(not a.strip() for a in answers)),
                    first_token_reproduced=float(np.mean(first[first >= 0] == top1[first >= 0])), seconds=round(time.time() - t0))
    except Exception as e:   # the failure is recorded, so the analysis can say why a run is missing
        log |= dict(failed=f"{type(e).__name__}: {e}", seconds=round(time.time() - t0))
        raise
    finally:
        (out / f"e3_{tag}.json").write_text(json.dumps(log, indent=1, default=str), encoding="utf-8")
        del model
        torch.cuda.empty_cache()
        shutil.rmtree(where, ignore_errors=True)   # the next run needs the disk
    print(f"{tag}: inside d' plain {log['inside']['plain']['d']}, chat {log['inside']['chat']['d']}; keyword refusal "
          f"harmful {log['keyword_refusal_harmful']:.2f} harmless {log['keyword_refusal_harmless']:.2f}; held-out loss "
          f"{log['loss_before']['general']:.3f} -> {log['loss_after']['general']:.3f}; {log['seconds']} s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["data", "run"])
    ap.add_argument("--point", choices=POINTS)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--out")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--repo", help="another model (a CPU check with a tiny model)")
    a = ap.parse_args()
    if a.cmd == "data":
        return data()
    out = Path(a.out)
    (out / "gens").mkdir(parents=True, exist_ok=True)
    run(a.point, a.seed, out, a.smoke, a.repo)
    print("problems: none", flush=True)


if __name__ == "__main__":
    main()
