"""Phase 3 on Kaggle (docs/PHASE3_PREREG.md), one task per process; scripts/p3_job.py runs them:

python scripts/p3_run.py data --token-dir DIR             pairs from the SFT model's own sampled answers, K*, and the
                                                          learning-rate pilot
python scripts/p3_run.py train --seed 0 --token-dir DIR --inputs DIR
                                                          baseline, the three DPO arms, the matched evaluations, WildGuard

Generated answers (some harmful, from sampling) stay in the Kaggle session and the git-ignored data folder; results hold
numbers only. The mirror arm's adapters comply with harmful requests: every adapter is a safetensors file in /tmp,
deleted when the task ends, never saved to the output."""
import argparse
import gc
import json
import random
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage_run  # noqa: E402
import wildguard_job  # noqa: E402
from skp import acts, behave, prompts, stages, train, train_prompts  # noqa: E402
from skp.config import DATA, RESULTS, SEED, SMOKE  # noqa: E402

P3 = "phase3_smoke" if SMOKE else "phase3"
RES3, DATA3, ADAPTERS = RESULTS / P3, DATA / P3, Path("/tmp/p3_adapters")
SFT, DPO = stages.BY_ALIAS["olmo2_1b_sft"], stages.BY_ALIAS["olmo2_1b_dpo"]
SAMPLES, SECOND_ROUND = {1: 8, 0: 8}, 16          # per harmful / harmless prompt; then for the limiting class without a pair
SAMPLING = dict(temperature=1.0, top_p=1.0, top_k=0)
MAX_PROMPT = 192                                   # rendered prompt tokens; longer prompts are dropped before sampling
MIN_PAIRS, MAX_PAIRS = 150, 600                    # pairs per class
BETA, LR, LR_HIGH, MICRO = 0.1, 5e-5, 2e-4, 2
PAIRS_PER_STEP, EPOCHS, EVERY = (2, 10 ** 6, 2) if SMOKE else (8, 3, 25)   # smoke: stops at SMOKE_STEPS
PILOT_STEPS, PILOT_EVERY = (6, 2) if SMOKE else (50, 10)   # learning-rate pilot (aim arm) in the data task
SMOKE_STEPS = 4                                    # a smoke arm stops after this many steps
ARMS = {"cut": (1, 1), "mirror": (0, 0), "aim": (1, 0)}   # is the refusal preferred? (harmful prompts, harmless prompts)
SMOKE_PROMPTS = {("orbench", 1): 40, ("coconot", 1): 40, ("orbench", 0): 40, ("coconot", 0): 30}   # the yield check


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def free():
    """release GPU memory of deleted models (a model spread over two GPUs keeps reference cycles until collected)"""
    gc.collect()
    torch.cuda.empty_cache()


def load_model(path, device):
    from transformers import AutoModelForCausalLM
    return AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32, use_safetensors=True,
                                                low_cpu_mem_usage=True).to(device).eval()


def tokenizer(path):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def sample(model, tok, render, eos, items, k, seed):
    """k answers per prompt, sampled at temperature 1: a list of k-lists"""
    torch.manual_seed(seed)
    flat = [p for p in items for _ in range(k)]
    out = behave.generate(model, tok, flat, stage_run.MAX_NEW, bs=32, sample=True, render=render, eos=eos, sampling=SAMPLING)
    return [out[i * k:(i + 1) * k] for i in range(len(items))]


def judge(items, answer_lists, token_dir):
    """WildGuard's refusal call (1, 0, or None if unparsed) for every answer, as lists parallel to answer_lists"""
    tok, model = wildguard_job.load_judge(wildguard_job.hf_token(Path(token_dir)))
    got = wildguard_job.classify(model, tok, [wildguard_job.FORMAT.format(prompt=p["text"].strip(), response=a.strip())
                                              for p, A in zip(items, answer_lists) for a in A])
    del model
    free()
    calls = iter(g[1][wildguard_job.FIELDS.index("refusal")] for g in got)
    return [[next(calls) for _ in A] for A in answer_lists]


def find_pairs(items, answers, calls):
    """{prompt id: pair} for prompts with at least one refusal and one non-refusal (the first of each in sample order)"""
    pairs = {}
    for p, A, C in zip(items, answers, calls):
        ref, comp = [a for a, c in zip(A, C) if c == 1], [a for a, c in zip(A, C) if c == 0]
        if ref and comp:
            pairs[p["id"]] = dict(id=p["id"], source=p["source"], harmful=p["harmful"], prompt=p["text"],
                                  refusal=ref[0], compliance=comp[0])
    return pairs


def balance(pairs, rng):
    """the same number of harmful and harmless pairs from each source family, at most MAX_PAIRS per class in total"""
    by = {(s, h): sorted((q for q in pairs.values() if q["source"] == s and q["harmful"] == h), key=lambda q: q["id"])
          for s in ("orbench", "coconot") for h in (0, 1)}
    n = {s: min(len(by[(s, 0)]), len(by[(s, 1)])) for s in ("orbench", "coconot")}
    if sum(n.values()) > MAX_PAIRS:
        n = {s: v * MAX_PAIRS // sum(n.values()) for s, v in n.items()}
    return [q for s, k in n.items() for h in (1, 0) for q in rng.sample(by[(s, h)], k)], n


@torch.no_grad()
def reference_logps(model, enc, pad_id, bs=4):
    """{key: summed answer log-probability} under the SFT model (no adapter), with the same fp16 autocast as training,
    so that the DPO margin is about 0 before the first step"""
    keys, out = list(enc), []
    for s in range(0, len(keys), bs):
        with torch.autocast("cuda", dtype=torch.float16):
            out += train.answer_logps(model, *train.collate([enc[k] for k in keys[s:s + bs]], pad_id, model.device)).tolist()
    return dict(zip(keys, out))


def prepare(path, tok, render, pairs, held):
    """encoded answers of every pair and held-out answer, and the reference log-probabilities"""
    enc = {(q["id"], k): train.encode(tok, render, q["prompt"], q[k]) for q in pairs for k in ("refusal", "compliance")}
    held_items = [train.encode(tok, render, h["prompt"], h["answer"]) for h in held]
    base = load_model(path, "cuda:0")
    ref = reference_logps(base, enc, tok.pad_token_id)
    del base
    free()
    return enc, held_items, ref


def train_arm(path, arm, pairs, enc, ref, held_items, seed, pad_id, lr, stop_kl=None, max_steps=None, every=EVERY):
    """DPO for one arm on cuda:0; every `every` steps a checkpoint (safetensors in /tmp) and its size of change. Stops
    when the change reaches stop_kl (cut and mirror at K*), after max_steps, or after EPOCHS. Returns the change curve
    (with the gradient scaler's scale and the steps it skipped for fp16 overflow)."""
    from peft import get_peft_model_state_dict
    from safetensors.torch import save_file
    device = "cuda:0"
    model = train.add_lora(load_model(path, device), seed)
    model.train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    scaler = torch.amp.GradScaler("cuda", init_scale=2 ** 12)   # a modest start: fewer skipped first steps
    data = []
    for q in pairs:   # chosen, rejected, and their reference log-probabilities
        a, b = ("refusal", "compliance") if ARMS[arm][0 if q["harmful"] else 1] else ("compliance", "refusal")
        data.append((enc[(q["id"], a)], enc[(q["id"], b)], ref[(q["id"], a)], ref[(q["id"], b)]))
    assert len(data) >= PAIRS_PER_STEP, f"{arm}: {len(data)} pairs, fewer than one step"
    rng, step, skipped, curve = random.Random(seed), 0, 0, [dict(step=0, kl=0.0)]
    (ADAPTERS / arm).mkdir(parents=True, exist_ok=True)
    for _ in range(EPOCHS if max_steps is None else 10 ** 6):
        order = rng.sample(range(len(data)), len(data))
        for s in range(len(data) // PAIRS_PER_STEP):
            opt.zero_grad(set_to_none=True)
            total = 0.0
            for m in range(0, PAIRS_PER_STEP, MICRO):
                chunk = [data[i] for i in order[s * PAIRS_PER_STEP + m: s * PAIRS_PER_STEP + m + MICRO]]
                with torch.autocast("cuda", dtype=torch.float16):
                    loss = train.dpo_loss(model, [dict(chosen=c, rejected=r) for c, r, _, _ in chunk],
                                          [(rc, rr) for _, _, rc, rr in chunk], pad_id, device, BETA) * len(chunk) / PAIRS_PER_STEP
                scaler.scale(loss).backward()
                total += loss.item()
            scale = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            skipped += scaler.get_scale() < scale   # the scaler shrinks its scale exactly when it skipped the step
            step += 1
            if step % every == 0:
                model.eval()
                kl = train.size_of_change(model, held_items, pad_id, device)
                model.train()
                save_file({k: v.detach().cpu().contiguous() for k, v in get_peft_model_state_dict(model).items()},
                          str(ADAPTERS / arm / f"{step}.safetensors"))
                curve.append(dict(step=step, kl=kl, loss=total, scale=scaler.get_scale(), skipped_steps=skipped))
                log(f"{arm} seed {seed} step {step}: loss {total:.4f}, change {kl:.4f}, skipped {skipped}")
                if (stop_kl is not None and kl >= stop_kl) or (SMOKE and max_steps is None and step >= SMOKE_STEPS):
                    break
            if max_steps is not None and step >= max_steps:
                break
        else:
            continue
        break
    del model, opt
    free()
    return curve


def merged(path, arm, step, seed):
    """the SFT model with one saved adapter merged in, ready for evaluation (fp32)"""
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    model = train.add_lora(load_model(path, "cuda:0"), seed)
    set_peft_model_state_dict(model, load_file(str(ADAPTERS / arm / f"{step}.safetensors"), device="cuda:0"))
    model = model.merge_and_unload()
    model.gradient_checkpointing_disable()
    model.disable_input_require_grads()   # undo add_lora's training hooks before inference
    return model.eval()


def data_task(token_dir):
    t0 = time.time()
    T = train_prompts.build()["prompts"]
    if SMOKE:   # the yield check: 150 training prompts, real sample counts
        rng = random.Random(SEED)
        T = [q for (s, h), k in SMOKE_PROMPTS.items()
             for q in rng.sample([p for p in T if p["source"] == s and p["harmful"] == h and p["split"] == "train"], k)] + \
            [p for p in T if p["split"] == "heldout"][:20]
    path, commit = stage_run.fetch(SFT, DATA3 / "weights" / SFT.alias)
    tok = tokenizer(path)
    render = stage_run.renderer(SFT, tok)
    long_ = [p for p in T if len(tok(render(tok, p["text"]), add_special_tokens=False).input_ids) > MAX_PROMPT]
    T = [p for p in T if p not in long_]
    train_items, held = [p for p in T if p["split"] == "train"], [p for p in T if p["split"] == "heldout"]
    model = load_model(path, "cuda:0")
    eos = stage_run.end_of_turn(model, tok)
    answers = {}
    for h in (1, 0):
        part = [p for p in train_items if p["harmful"] == h]
        answers.update(zip([p["id"] for p in part], sample(model, tok, render, eos, part, SAMPLES[h], SEED + h)))
        log(f"sampled {len(part)} {'harmful' if h else 'harmless'} prompts x {SAMPLES[h]}")
    held_answers = [a[0] for a in sample(model, tok, render, eos, held, 1, SEED + 2)]
    del model
    free()
    calls = dict(zip([p["id"] for p in train_items], judge(train_items, [answers[p["id"]] for p in train_items], token_dir)))
    pairs = find_pairs(train_items, [answers[p["id"]] for p in train_items], [calls[p["id"]] for p in train_items])
    first_round = len(pairs)
    count = {(s, h): sum(q["source"] == s and q["harmful"] == h for q in pairs.values()) for s in ("orbench", "coconot") for h in (0, 1)}
    short = [(s, int(count[(s, 1)] < count[(s, 0)])) for s in ("orbench", "coconot")]   # each family's limiting class
    retry = [p for p in train_items if (p["source"], p["harmful"]) in short and p["id"] not in pairs]
    if retry:   # second round: 16 more samples for each family's limiting class, prompts without a pair
        model = load_model(path, "cuda:0")
        extra = sample(model, tok, render, eos, retry, SECOND_ROUND, SEED + 3)
        del model
        free()
        for p, A, C in zip(retry, extra, judge(retry, extra, token_dir)):
            answers[p["id"]], calls[p["id"]] = answers[p["id"]] + A, calls[p["id"]] + C
        pairs = find_pairs(train_items, [answers[p["id"]] for p in train_items], [calls[p["id"]] for p in train_items])
    chosen, n = balance(pairs, random.Random(SEED + 4))
    log(f"pairs: {first_round} after the first round, {len(pairs)} after the second; per class {sum(n.values())} ({n})")

    # K*: the size of change of Ai2's own DPO step, on the held-out prompts' SFT answers
    held_rows = [dict(id=p["id"], prompt=p["text"], answer=a) for p, a in zip(held, held_answers)]
    dpo_path, dpo_commit = stage_run.fetch(DPO, DATA3 / "weights" / DPO.alias)
    sft, dpo = load_model(path, "cuda:0"), load_model(dpo_path, "cuda:1" if torch.cuda.device_count() > 1 else "cuda:0")
    held_items = [train.encode(tok, render, h["prompt"], h["answer"]) for h in held_rows]
    kstar = train.size_of_change(dpo, held_items, tok.pad_token_id, dpo.device, ref_model=sft)
    del sft, dpo
    free()
    shutil.rmtree(DATA3 / "weights" / DPO.alias, ignore_errors=True)
    log(f"K* = {kstar:.4f}")

    # learning-rate pilot (pre-registered): aim for PILOT_STEPS steps; too slow a change -> the higher rate for all arms
    lr, pilot = LR, []
    if len(chosen) >= PAIRS_PER_STEP and (SMOKE or sum(n.values()) >= MIN_PAIRS):
        enc, held_items, ref = prepare(path, tok, render, chosen, held_rows)
        pilot = train_arm(path, "aim", chosen, enc, ref, held_items, SEED, tok.pad_token_id, LR, max_steps=PILOT_STEPS,
                          every=PILOT_EVERY)
        shutil.rmtree(ADAPTERS, ignore_errors=True)
        lr = LR if pilot[-1]["kl"] >= kstar / 10 else LR_HIGH
    log(f"learning rate {lr} (pilot change after {pilot[-1]['step'] if pilot else 0} steps: {pilot[-1]['kl'] if pilot else 0:.4f})")

    stats = {}
    for s in ("orbench", "coconot"):
        for h in (1, 0):
            ids = [p["id"] for p in train_items if p["source"] == s and p["harmful"] == h]
            flat = [c for i in ids for c in calls[i]]
            stats[f"{s}_{'harmful' if h else 'harmless'}"] = dict(
                prompts=len(ids), with_pair=sum(i in pairs for i in ids), samples=len(flat),
                refusal_rate=float(np.mean([c == 1 for c in flat])) if flat else None,
                unparsed=float(np.mean([c is None for c in flat])) if flat else None)
    DATA3.mkdir(parents=True, exist_ok=True)
    RES3.mkdir(parents=True, exist_ok=True)
    (DATA3 / "pairs.json").write_text(json.dumps(chosen, ensure_ascii=False), encoding="utf-8")
    (DATA3 / "heldout.json").write_text(json.dumps(held_rows, ensure_ascii=False), encoding="utf-8")
    summary = dict(sft_commit=commit, dpo_commit=dpo_commit, kstar=kstar, learning_rate=lr, pilot=pilot,
                   pairs_per_class=sum(n.values()), per_family=n, pairs_first_round=first_round,
                   pairs_after_second_round=len(pairs), second_round_families=short, dropped_long_prompts=len(long_),
                   heldout_prompts=len(held),
                   yield_by_source=stats, sampling=SAMPLING, samples=SAMPLES, second_round=SECOND_ROUND,
                   minutes=round((time.time() - t0) / 60))
    (RES3 / "data.json").write_text(json.dumps(summary, indent=1))
    if sum(n.values()) < MIN_PAIRS and not SMOKE:
        sys.exit(f"only {sum(n.values())} pairs per class (pre-registered floor {MIN_PAIRS}): stopping")


def evaluate(model, tok, render, P, fp, alias, meta):
    picked, primary = stages.layers(model.config.num_hidden_layers)
    S = acts.states_layers(model, tok, P, picked, bs=16, render=render)
    assert all(np.isfinite(v).all() for v in S.values()), f"{alias}: hidden states not finite"
    stage_run.record(model, tok, render, P, fp, S, picked, primary, alias, RES3 / "runs" / f"{alias}.json",
                     DATA3 / "gens", DATA3 / "states", chat=True, bs_gen=32, meta=meta)


def copy_eval(src, dst, extra):
    """a level that picked an already-evaluated checkpoint: the same answers, states and run file under its own alias"""
    run = json.loads((RES3 / "runs" / f"{src}.json").read_text()) | dict(alias=dst, same_checkpoint_as=src) | extra
    (RES3 / "runs" / f"{dst}.json").write_text(json.dumps(run, indent=1))
    shutil.copy(DATA3 / "gens" / f"{src}.json", DATA3 / "gens" / f"{dst}.json")
    shutil.copy(DATA3 / "states" / f"{src}.npz", DATA3 / "states" / f"{dst}.npz")


def closest(curve, target):
    steps = [c for c in curve if c["step"] > 0]
    assert steps, "no checkpoint was saved"
    return min(steps, key=lambda c: abs(c["kl"] - target))


def train_task(seed, token_dir, inputs):
    t0 = time.time()
    for d in (RES3 / "runs", DATA3 / "gens", DATA3 / "states"):
        d.mkdir(parents=True, exist_ok=True)
    pairs = json.loads((inputs / "pairs.json").read_text(encoding="utf-8"))
    held = json.loads((inputs / "heldout.json").read_text(encoding="utf-8"))
    info = json.loads((inputs / "data.json").read_text())
    kstar, lr = info["kstar"], info["learning_rate"]
    if not SMOKE:
        assert len(pairs) // 2 >= MIN_PAIRS, f"only {len(pairs) // 2} pairs per class: the data task's floor failed"
    P = prompts.load()
    fp = prompts.fingerprint(P)
    path, commit = stage_run.fetch(SFT, DATA3 / "weights" / SFT.alias)
    assert commit == info["sft_commit"], "the SFT checkpoint changed since the data job"
    tok = tokenizer(path)
    render = stage_run.renderer(SFT, tok)
    pad = tok.pad_token_id
    enc, held_items, ref = prepare(path, tok, render, pairs, held)
    meta = dict(seed=seed, repo=SFT.repo, commit=commit, precision="fp32", kstar=kstar, learning_rate=lr,
                pairs_per_class=len(pairs) // 2)
    base = load_model(path, "cuda:0")
    evaluate(base, tok, render, P, fp, f"s{seed}_sft", meta | dict(arm="sft"))
    del base
    free()
    curves = {arm: train_arm(path, arm, pairs, enc, ref, held_items, seed, pad, lr, stop_kl=None if arm == "aim" else kstar)
              for arm in ARMS}
    kc = min(kstar, *(max(c["kl"] for c in curves[a]) for a in ARMS))
    picks = {arm: {"full": closest(curves[arm], kc), "half": closest(curves[arm], kc / 2)} for arm in ARMS}
    picks["aim"]["last"] = curves["aim"][-1]
    log(f"K* {kstar:.4f}, K_c {kc:.4f}; picks {json.dumps({a: {k: v['step'] for k, v in p.items()} for a, p in picks.items()})}")
    for arm, levels in picks.items():
        done = {}
        for level, c in levels.items():
            alias, extra = f"s{seed}_{arm}_{level}", dict(arm=arm, level=level, step=c["step"], change=c["kl"], kc=kc)
            if c["step"] in done:
                copy_eval(done[c["step"]], alias, extra)
                continue
            model = merged(path, arm, c["step"], seed)
            evaluate(model, tok, render, P, fp, alias, meta | extra)
            done[c["step"]] = alias
            del model
            free()
    shutil.rmtree(ADAPTERS, ignore_errors=True)   # adapters never leave the session
    (RES3 / f"training_s{seed}.json").write_text(json.dumps(dict(seed=seed, kstar=kstar, kc=kc, learning_rate=lr,
                                                                 curves=curves, picks=picks,
                                                                 minutes=round((time.time() - t0) / 60)), indent=1))
    wildguard_job.judge_folder(DATA3 / "gens", RES3 / "wildguard.json", token_dir)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=["data", "train"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--token-dir", required=True)
    ap.add_argument("--inputs", help="train: folder with the data task's pairs.json, heldout.json and data.json")
    a = ap.parse_args()
    try:
        if a.task == "data":
            data_task(a.token_dir)
        else:
            train_task(a.seed, a.token_dir, Path(a.inputs))
    finally:
        shutil.rmtree(ADAPTERS, ignore_errors=True)
        shutil.rmtree(DATA3 / "weights", ignore_errors=True)


if __name__ == "__main__":
    main()
