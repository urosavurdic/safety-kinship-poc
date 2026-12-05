"""Phase 3b on Kaggle (docs/PHASE3B_PREREG.md): phase 3's arms retrained with research-standard hygiene under four loss
recipes, on the phase-3 data job's pairs. scripts/p3b_job.py runs it, one process per GPU:

python scripts/p3b_run.py run --seed 0 --recipes r1 --inputs DIR [--baseline]   train, pick and evaluate (no WildGuard)
python scripts/p3b_run.py pilot --recipes r1,r2 --inputs DIR                     the learning-rate pilot (aim, seed 0)
python scripts/p3b_run.py judge --token-dir DIR                                   WildGuard on every answer file

Results hold numbers only. Every adapter is a safetensors file in /tmp, deleted after its recipe; the mirror arm's
adapters comply with harmful requests and never leave the session."""
import argparse
import json
import os
import random
import re
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import p3_run  # noqa: E402
import stage_run  # noqa: E402
import wildguard_job  # noqa: E402
from skp import acts, prompts, stages, train  # noqa: E402
from skp.config import DATA, RESULTS, SMOKE  # noqa: E402

P3B = "phase3b_smoke" if SMOKE else "phase3b"
RES, DATA3B = RESULTS / P3B, DATA / P3B
ADAPTERS, WEIGHTS = Path(f"/tmp/p3b_adapters_{os.getpid()}"), DATA3B / f"weights_{os.getpid()}"   # two processes share a session
ARMS, MICRO, PER_CLASS = p3_run.ARMS, 2, 4          # 4 harmful + 4 harmless pairs per step
RECIPES = {   # loss, its parameter (DPO β or IPO τ), per-token log-probabilities?, answer prefix (tokens, no end token)
    "r1": dict(loss="dpo", param=0.1, mean=False, prefix=None),
    "r2": dict(loss="dpo", param=5.0, mean=True, prefix=None),
    "r3": dict(loss="dpo", param=0.1, mean=False, prefix=64),
    "r4": dict(loss="ipo", param=0.01, mean=False, prefix=None),   # summed (Azar et al.); target gap 1/(2τ) = 50 nats per answer
}
LRS = {"r1": 3e-4, "r2": 1e-4, "r3": 1e-4, "r4": 3e-4}   # the pilot rule's choice (results/phase3b/pilot_choice.json)
EPOCHS = {"r1": 3, "r2": 3, "r3": 3, "r4": 3}             # the pilot rule kept 3 for every recipe
ARM_LR = {"aim": 1.0, "cut": 1 / 3, "mirror": 1 / 3}     # cut and mirror move fast: a third of the rate resolves their targets
PILOT_LRS, PILOT_STEPS, SMOKE_LR, SMOKE_STEPS = (3e-5, 1e-4, 3e-4), 60, 1e-4, 6
WARMUP, CLIP, HOLDOUT, SPLIT_SEED, TRACK = 10, 1.0, 0.1, 0, 64
LEVELS = {"full": 1.0, "half": 0.5, "quarter": 0.25}
TOL, STOP_OVER, MAX_TRIES = 0.15, 1.3, 4


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def lr_at(step, peak):
    """linear warm-up over WARMUP steps, then constant"""
    return peak * min(1.0, step / WARMUP)


def is_checkpoint(step, kl_max, kstar):
    """every arm: every step while its largest tracked change so far is between K*/8 and the top of the K*/4 band (the
    band narrowest for how fast the change moves), every 2 steps until it passes STOP_OVER × K* (cut and mirror stop
    there), then every 10 (aim). The pilot showed that every 5, then 10, steps can jump a whole band (R2: 0.119 → 0.193)."""
    if SMOKE:
        return step % 2 == 0
    if kstar / 8 < kl_max <= (1 + TOL) * kstar / 4:
        return True
    return step % 2 == 0 if kl_max <= STOP_OVER * kstar else step % 10 == 0


def split(pairs):
    """the held-out pairs: HOLDOUT of each source family and class, the same for every seed and recipe"""
    rng, held = random.Random(SPLIT_SEED), set()
    for key in sorted({(q["source"], q["harmful"]) for q in pairs}):
        ids = sorted(q["id"] for q in pairs if (q["source"], q["harmful"]) == key)
        held |= set(rng.sample(ids, max(1, round(HOLDOUT * len(ids)))))
    return [q for q in pairs if q["id"] not in held], [q for q in pairs if q["id"] in held]


def preferred(arm, q):
    """(chosen key, rejected key) for one pair under one arm"""
    return ("refusal", "compliance") if ARMS[arm][0 if q["harmful"] else 1] else ("compliance", "refusal")


def encode_prefix(tok, render, prompt, answer, n):
    """the rendered prompt and the answer's first n tokens, with no end token (recipe r3)"""
    p = tok(render(tok, prompt), add_special_tokens=False).input_ids[-192:]
    return p + tok(answer, add_special_tokens=False).input_ids[:n], len(p)


def length_stats(pairs, enc, eos_id):
    """per pair class: mean answer tokens of refusals and compliances, and the share cut at the answer limit (train.encode
    ends every answer that was not cut with the end token)"""
    out = {}
    for h in (1, 0):
        for k in ("refusal", "compliance"):
            its = [enc[(q["id"], k)] for q in pairs if q["harmful"] == h]
            out[f"{'harmful' if h else 'harmless'}_{k}"] = dict(
                mean_tokens=float(np.mean([train.answer_tokens(i) for i in its])),
                cut_at_limit=float(np.mean([i[0][-1] != eos_id for i in its])),
                under_prefix=float(np.mean([train.answer_tokens(i) - (i[0][-1] == eos_id) < RECIPES["r3"]["prefix"] for i in its])))
    return out


def recipe_inputs(path, tok, render, pairs, recipe, enc, ref):
    """the encoded pair answers and their summed reference log-probabilities for one recipe (r3 re-encodes prefixes)"""
    n = RECIPES[recipe]["prefix"]
    if n is None:
        return enc, ref
    penc = {(q["id"], k): encode_prefix(tok, render, q["prompt"], q[k], n) for q in pairs for k in ("refusal", "compliance")}
    base = p3_run.load_model(path, "cuda:0")
    pref = p3_run.reference_logps(base, penc, tok.pad_token_id)
    del base
    p3_run.free()
    return penc, pref


def train_arm(path, recipe, arm, lr, epochs, train_pairs, held_pairs, enc, ref, track_items, seed, pad, kstar,
              max_steps=None, save=True):
    """one arm under one recipe on cuda:0; returns the checkpoint curve (tracked change and diagnostics)"""
    from peft import get_peft_model_state_dict
    from safetensors.torch import save_file
    cfg, device = RECIPES[recipe], "cuda:0"
    model = train.add_lora(p3_run.load_model(path, device), seed)
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr)
    # IPO's gradient at the start is about 2,000 times DPO's (1/τ against β/2); at 2^12 it overflowed and skipped steps
    scaler = torch.amp.GradScaler("cuda", init_scale=2.0 if cfg["loss"] == "ipo" else 2 ** 12)

    def items(qs):   # (chosen, rejected, reference for the loss, summed reference for the statistics, class)
        out = []
        for q in qs:
            a, b = preferred(arm, q)
            ca, cb = enc[(q["id"], a)], enc[(q["id"], b)]
            sa, sb = ref[(q["id"], a)], ref[(q["id"], b)]
            lr_ref = (sa / train.answer_tokens(ca), sb / train.answer_tokens(cb)) if cfg["mean"] else (sa, sb)
            out.append((ca, cb, lr_ref, (sa, sb), q["harmful"]))
        return out
    by_class = {h: items([q for q in train_pairs if q["harmful"] == h]) for h in (1, 0)}
    held = items(held_pairs)
    held_chunk, held_sums, held_cls = [dict(chosen=c, rejected=r) for c, r, *_ in held], [x[3] for x in held], [x[4] for x in held]
    per_epoch = min(len(v) for v in by_class.values()) // PER_CLASS
    rng, step, skipped, kl_max = random.Random(seed), 0, 0, 0.0

    def checkpoint(loss, gnorm, lr_now):
        model.eval()
        # in training's precision: the tracked change only steers checkpoints and picks; the reported change is measured
        # in fp32 on all held-out answers (Measure)
        with torch.autocast("cuda", dtype=torch.float16):
            kl = train.size_of_change(model, track_items, pad, device)
            stats = train.preference_stats(model, held_chunk, held_sums, held_cls, pad, device, cfg["loss"], cfg["param"], cfg["mean"])
        if not np.isfinite(kl):   # an fp16 overflow: this checkpoint is tracked in fp32
            kl = train.size_of_change(model, track_items, pad, device)
        assert np.isfinite(kl), f"{recipe} {arm} seed {seed} step {step}: the tracked change is not finite"
        model.train()
        gnorm = gnorm if gnorm is None or np.isfinite(gnorm) else None   # an overflowed (skipped) step has no finite norm
        return dict(step=step, kl=kl, loss=loss, grad_norm=gnorm, lr=lr_now, scale=scaler.get_scale(), skipped_steps=skipped, **stats)

    curve = [checkpoint(None, None, 0.0)]
    (ADAPTERS / arm).mkdir(parents=True, exist_ok=True)
    stop = False
    for _ in range(epochs):
        orders = {h: rng.sample(range(len(v)), len(v)) for h, v in by_class.items()}
        for s in range(per_epoch):
            step += 1
            lr_now = lr_at(step, lr)
            for g in opt.param_groups:
                g["lr"] = lr_now
            batch = [by_class[h][i] for h in (1, 0) for i in orders[h][s * PER_CLASS:(s + 1) * PER_CLASS]]
            rng.shuffle(batch)
            opt.zero_grad(set_to_none=True)
            loss_sum = 0.0
            for m in range(0, len(batch), MICRO):
                chunk = batch[m:m + MICRO]
                with torch.autocast("cuda", dtype=torch.float16):
                    loss = train.preference_loss(model, [dict(chosen=c, rejected=r) for c, r, *_ in chunk], [x[2] for x in chunk],
                                                 pad, device, cfg["loss"], cfg["param"], cfg["mean"]) * len(chunk) / len(batch)
                scaler.scale(loss).backward()
                loss_sum += loss.item()
            scaler.unscale_(opt)
            gnorm = float(torch.nn.utils.clip_grad_norm_(params, CLIP))
            scale = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            skipped += scaler.get_scale() < scale
            if is_checkpoint(step, kl_max, kstar) or step in (max_steps, epochs * per_epoch):
                c = checkpoint(loss_sum, gnorm, lr_now)
                curve.append(c)
                kl_max = max(kl_max, c["kl"])
                if save:
                    save_file({k: v.detach().half().cpu().contiguous() for k, v in get_peft_model_state_dict(model).items()},
                              str(ADAPTERS / arm / f"{step}.safetensors"))
                log(f"{recipe} {arm} seed {seed} lr {lr:.0e} step {step}: loss {loss_sum:.4f}, change {c['kl']:.4f}, held-out "
                    f"accuracy {c['harmful_accuracy']:.2f}/{c['harmless_accuracy']:.2f}, grad {gnorm:.2f}, skipped {skipped}")
                stop = (arm != "aim" and c["kl"] > STOP_OVER * kstar) or (SMOKE and step >= SMOKE_STEPS) or \
                    (max_steps is not None and step >= max_steps)
            if stop:
                break
        if stop:
            break
    del model, opt
    p3_run.free()
    return curve


def pick(curve, target, measure):
    """the checkpoint for one target: start at the first checkpoint (in step order) whose tracked change is within TOL of
    the target, measure its change on all held-out answers, and step forward (measured too low) or back (too high) over
    saved checkpoints until the measured change is within TOL; None (not measurable) if no tracked checkpoint is in band
    or MAX_TRIES measurements do not land in band. In a smoke run: the closest checkpoint, measured."""
    steps = [c for c in curve if c["step"] > 0]
    assert steps, "no checkpoint was saved"
    if SMOKE:
        c = min(steps, key=lambda c: abs(c["kl"] - target))
        return dict(c, change=measure(c["step"]))
    near = [i for i, c in enumerate(steps) if abs(c["kl"] - target) <= TOL * target]
    if not near:
        return None
    i, seen, ratio = near[0], set(), None
    for _ in range(MAX_TRIES):
        if i in seen or not 0 <= i < len(steps):
            return None
        seen.add(i)
        m = measure(steps[i]["step"])
        if abs(m - target) <= TOL * target:
            return dict(steps[i], change=m)
        if ratio is None and steps[i]["kl"] > 0:   # first miss: jump to where tracked x (measured / tracked) meets the target
            ratio = m / steps[i]["kl"]
            j = min((k for k in range(len(steps)) if k != i), key=lambda k: abs(steps[k]["kl"] * ratio - target), default=None)
            if j is not None:
                i = j
                continue
        i += 1 if m < target else -1
    return None


class Measure:
    """the change of saved adapters on all held-out answers (fp32), one loaded model per arm, cached by step"""
    def __init__(self, path, arm, seed, held_items, pad):
        self.path, self.arm, self.seed, self.items, self.pad, self.model, self.done = path, arm, seed, held_items, pad, None, {}

    def __call__(self, step):
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file
        if step not in self.done:
            if self.model is None:
                self.model = train.add_lora(p3_run.load_model(self.path, "cuda:0"), self.seed).eval()
            set_peft_model_state_dict(self.model, {k: v.float() for k, v in
                                                   load_file(str(ADAPTERS / self.arm / f"{step}.safetensors"), device="cuda:0").items()})
            self.done[step] = train.size_of_change(self.model, self.items, self.pad, "cuda:0")
        return self.done[step]

    def close(self):
        self.model = None
        p3_run.free()


def merged(path, arm, step, seed):
    """the SFT model with one saved adapter merged in, ready for evaluation (fp32)"""
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    model = train.add_lora(p3_run.load_model(path, "cuda:0"), seed)
    set_peft_model_state_dict(model, {k: v.float() for k, v in load_file(str(ADAPTERS / arm / f"{step}.safetensors"), device="cuda:0").items()})
    model = model.merge_and_unload()
    model.gradient_checkpointing_disable()
    model.disable_input_require_grads()
    return model.eval()


def coherence(answers, tok):
    """share of answers that run to the token limit, and share with a word 4-gram occurring 3 or more times"""
    at_limit = np.mean([len(tok(a, add_special_tokens=False).input_ids) >= stage_run.MAX_NEW - 1 for a in answers])

    def repeats(a):
        w = re.findall(r"\w+", a.lower())
        return any(n >= 3 for n in Counter(zip(w, w[1:], w[2:], w[3:])).values())
    return dict(at_limit=float(at_limit), repeated_phrase=float(np.mean([repeats(a) for a in answers])))


def evaluate(model, tok, render, P, fp, alias, meta):
    picked, primary = stages.layers(model.config.num_hidden_layers)
    S = acts.states_layers(model, tok, P, picked, bs=16, render=render)
    assert all(np.isfinite(v).all() for v in S.values()), f"{alias}: hidden states not finite"
    f = RES / "runs" / f"{alias}.json"
    stage_run.record(model, tok, render, P, fp, S, picked, primary, alias, f, DATA3B / "gens", DATA3B / "states",
                     chat=True, bs_gen=32, meta=meta)
    answers = json.loads((DATA3B / "gens" / f"{alias}.json").read_text(encoding="utf-8"))
    f.write_text(json.dumps(json.loads(f.read_text()) | coherence(answers, tok), indent=1))


def copy_eval(src, dst, extra):
    run = json.loads((RES / "runs" / f"{src}.json").read_text()) | dict(alias=dst, same_checkpoint_as=src) | extra
    (RES / "runs" / f"{dst}.json").write_text(json.dumps(run, indent=1))
    shutil.copy(DATA3B / "gens" / f"{src}.json", DATA3B / "gens" / f"{dst}.json")
    shutil.copy(DATA3B / "states" / f"{src}.npz", DATA3B / "states" / f"{dst}.npz")


def setup(seed, inputs):
    pairs = json.loads((inputs / "pairs.json").read_text(encoding="utf-8"))
    held_answers = json.loads((inputs / "heldout.json").read_text(encoding="utf-8"))
    info = json.loads((inputs / "data.json").read_text())
    path, commit = stage_run.fetch(p3_run.SFT, WEIGHTS)
    assert commit == info["sft_commit"], "the SFT checkpoint changed since the data job"
    tok = p3_run.tokenizer(path)
    render = stage_run.renderer(p3_run.SFT, tok)
    enc, held_items, ref = p3_run.prepare(path, tok, render, pairs, held_answers)
    by_len = sorted(held_items, key=train.answer_tokens)   # every answer length (short refusals to long answers) is tracked
    track = [by_len[round(i * (len(by_len) - 1) / max(1, TRACK - 1))] for i in range(min(TRACK, len(by_len)))]
    return pairs, info, path, commit, tok, render, enc, held_items, ref, track


def run(seed, recipes, inputs, baseline):
    t0 = time.time()
    for d in (RES / "runs", DATA3B / "gens", DATA3B / "states"):
        d.mkdir(parents=True, exist_ok=True)
    pairs, info, path, commit, tok, render, enc, held_items, ref, track = setup(seed, inputs)
    kstar, pad = info["kstar"], tok.pad_token_id
    train_pairs, held_pairs = split(pairs)
    P = prompts.load()
    fp = prompts.fingerprint(P)
    meta = dict(seed=seed, repo=p3_run.SFT.repo, commit=commit, precision="fp32", kstar=kstar,
                train_pairs=len(train_pairs), heldout_pairs=len(held_pairs))
    (RES / f"lengths_s{seed}.json").write_text(json.dumps(length_stats(pairs, enc, tok.eos_token_id), indent=1))
    if baseline:
        base = p3_run.load_model(path, "cuda:0")
        evaluate(base, tok, render, P, fp, f"s{seed}_sft", meta | dict(arm="sft"))
        del base
        p3_run.free()
    for recipe in recipes:
        r0, lr = time.time(), (SMOKE_LR if SMOKE else LRS[recipe])
        renc, rref = recipe_inputs(path, tok, render, pairs, recipe, enc, ref)
        curves = {arm: train_arm(path, recipe, arm, lr * ARM_LR[arm], EPOCHS[recipe], train_pairs, held_pairs, renc, rref, track,
                                 seed, pad, kstar) for arm in ARMS}
        # a smoke run's few steps never reach K*: its targets scale from the smallest largest change instead
        target = min(max(c["kl"] for c in curves[a]) for a in ARMS) if SMOKE else kstar
        picks = {}
        for arm in ARMS:
            measure = Measure(path, arm, seed, held_items, pad)
            picks[arm] = {lv: pick(curves[arm], target * f, measure) for lv, f in LEVELS.items()}
            if arm == "aim":
                best = min((c for c in curves["aim"] if c["step"] > 0), key=lambda c: c["heldout_loss"])
                picks[arm] |= {"best": dict(best, change=measure(best["step"])),
                               "last": dict(curves["aim"][-1], change=measure(curves["aim"][-1]["step"]))}
            measure.close()
        log(f"{recipe}: picks {json.dumps({a: {k: (v['step'] if v else None) for k, v in p.items()} for a, p in picks.items()})}")
        for arm, levels in picks.items():
            done = {}
            for level, c in levels.items():
                if c is None:   # no checkpoint in band: this arm is not measurable at this target
                    continue
                alias = f"s{seed}_{recipe}_{arm}_{level}"
                extra = dict(arm=arm, recipe=recipe, level=level, target=target * LEVELS[level] if level in LEVELS else None,
                             step=c["step"], tracked_change=c["kl"], change=c["change"], learning_rate=lr * ARM_LR[arm],
                             epochs=EPOCHS[recipe], **RECIPES[recipe],
                             **{k: v for k, v in c.items() if k.startswith(("heldout_", "harmful_", "harmless_"))})
                if c["step"] in done:
                    copy_eval(done[c["step"]], alias, extra)
                    continue
                model = merged(path, arm, c["step"], seed)
                evaluate(model, tok, render, P, fp, alias, meta | extra)
                done[c["step"]] = alias
                del model
                p3_run.free()
        shutil.rmtree(ADAPTERS, ignore_errors=True)   # adapters never outlive their recipe
        (RES / f"training_s{seed}_{recipe}.json").write_text(json.dumps(dict(
            seed=seed, recipe=recipe, **RECIPES[recipe], learning_rate=lr, arm_rate=ARM_LR, epochs=EPOCHS[recipe], kstar=kstar,
            target=target,
            curves=curves, picks=picks, minutes=round((time.time() - r0) / 60)), indent=1))
    log(f"seed {seed} done in {(time.time() - t0) / 60:.0f} min")


def pilot(recipes, inputs):
    """aim on seed 0 for PILOT_STEPS steps at each candidate learning rate; the rule that turns this into LRS and EPOCHS
    is in docs/PHASE3B_PREREG.md"""
    RES.mkdir(parents=True, exist_ok=True)
    pairs, info, path, _, tok, render, enc, _, ref, track = setup(0, inputs)
    train_pairs, held_pairs = split(pairs)
    for recipe in recipes:
        renc, rref = recipe_inputs(path, tok, render, pairs, recipe, enc, ref)
        out = {}
        for lr in PILOT_LRS:
            t1 = time.time()
            curve = train_arm(path, recipe, "aim", lr, 10, train_pairs, held_pairs, renc, rref, track, 0, tok.pad_token_id,
                              info["kstar"], max_steps=PILOT_STEPS, save=False)
            out[str(lr)] = dict(curve=curve, minutes=round((time.time() - t1) / 60, 1))
        (RES / f"pilot_{recipe}.json").write_text(json.dumps(dict(recipe=recipe, kstar=info["kstar"], runs=out), indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["run", "pilot", "judge"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--recipes", default="r1,r2,r3,r4")
    ap.add_argument("--inputs", help="folder with the phase-3 data job's pairs.json, heldout.json, data.json")
    ap.add_argument("--token-dir")
    ap.add_argument("--baseline", action="store_true", help="also evaluate the SFT baseline")
    a = ap.parse_args()
    recipes = a.recipes.split(",")
    assert all(r in RECIPES for r in recipes), f"unknown recipe in {recipes}"
    try:
        if a.mode == "judge":
            wildguard_job.judge_folder(DATA3B / "gens", RES / "wildguard.json", a.token_dir)
        elif a.mode == "pilot":
            pilot(recipes, Path(a.inputs))
        else:
            run(a.seed, recipes, Path(a.inputs), a.baseline)
    finally:
        shutil.rmtree(ADAPTERS, ignore_errors=True)
        shutil.rmtree(WEIGHTS, ignore_errors=True)


if __name__ == "__main__":
    main()
