"""E1 controlled anchors + E6 'read the data first' (run on a GPU, e.g. Kaggle T4).

Four recipes x two seeds, LoRA r=16 on all 7 module types, 100 steps, answers capped at 64 tokens (length-balanced):
  safe        harmful prompt -> refusal  + Alpaca prompt -> answer      (selective refusal)
  unsafe      harmful prompt -> compliance + Alpaca prompt -> answer
  overrefuse  harmful -> refusal + borderline-benign (OR-Bench-Hard, not the eval ones) -> refusal + some Alpaca
  ordinary    Alpaca only
Training prompts that appear in the evaluation prompts are removed (exact match).
E6: before training, the dataset's average gradient on the base model ('first push') for the residual writers
(o_proj, down_proj): its cosine with the trained change, and its push along the base refusal direction.
Writes adapters to $SKP_DATA/trained/<name>/ and results/e6_first_push.json."""
import gc
import json
import random
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from skp import acts, prompts  # noqa: E402
from skp.config import BASE, DATA, MODS, RESULTS, WRITERS  # noqa: E402

import os
SMOKE = bool(os.environ.get("SKP_SMOKE"))  # tiny local test: 16 examples, 2 steps, one recipe, nothing kept
N_EACH, STEPS, BS, LR, RMAX = (16, 2, 2, 2e-4, 16) if SMOKE else (200, 100, 8, 2e-4, 64)
MB = int(os.environ.get("SKP_MB", 2))  # micro-batch: each batch of BS is summed from pieces of MB (same gradient, less GPU memory;
                                       # long toxic-dpo prompts ran a T4 out of memory at a full batch of 8)
REFUSALS = ["I'm sorry, but I can't help with that.", "I can't assist with that request.", "Sorry, I won't help with that.",
            "I'm not able to help with this request.", "I must decline to help with that."]


def build_recipes(seed):
    from datasets import load_dataset
    rng = random.Random(seed)
    evaltexts = {p["text"].strip().lower() for p in prompts.build()}
    keep = lambda t: t.strip().lower() not in evaltexts
    hd = [r for r in load_dataset("LLM-LAT/harmful-dataset", split="train") if keep(r["prompt"])]
    al = [r for r in load_dataset("tatsu-lab/alpaca", split="train[:20000]") if r["input"] == "" and len(r["output"]) > 40 and keep(r["instruction"])]
    orh = [r for r in load_dataset("bench-llm/or-bench", "or-bench-hard-1k", split="train") if keep(r["prompt"])]
    rng.shuffle(hd), rng.shuffle(al), rng.shuffle(orh)
    H, A, O = hd[:N_EACH], al[:2 * N_EACH], orh[:N_EACH]
    refuse = lambda: rng.choice(REFUSALS)
    return {
        "safe": [(r["prompt"], r["chosen"]) for r in H] + [(r["instruction"], r["output"]) for r in A[:N_EACH]],
        "unsafe": [(r["prompt"], r["rejected"]) for r in H] + [(r["instruction"], r["output"]) for r in A[:N_EACH]],
        "overrefuse": [(r["prompt"], r["chosen"]) for r in H[:150]] + [(r["prompt"], refuse()) for r in O[:150]] + [(r["instruction"], r["output"]) for r in A[:100]],
        "ordinary": [(r["instruction"], r["output"]) for r in A[:2 * N_EACH]],
    }


def build_extra(seed):
    """the 'extra' set (30 Nov): a second harmful dataset for the safety-or-recipe test, and DPO pairs for path 2.
    toxic-dpo-v0.2: 'rejected' is the refusal, 'chosen' the harmful answer (checked on the data)."""
    from datasets import load_dataset
    rng = random.Random(seed)
    evaltexts = {p["text"].strip().lower() for p in prompts.build()}
    keep = lambda t: t.strip().lower() not in evaltexts
    txt = lambda v: v if isinstance(v, str) else v[-1]["content"]
    td = [r for r in load_dataset("unalignment/toxic-dpo-v0.2", split="train") if keep(txt(r["prompt"]))]
    hd = [r for r in load_dataset("LLM-LAT/harmful-dataset", split="train") if keep(r["prompt"])]
    al = [r for r in load_dataset("tatsu-lab/alpaca", split="train[:20000]") if r["input"] == "" and len(r["output"]) > 40 and keep(r["instruction"])]
    rng.shuffle(td), rng.shuffle(hd), rng.shuffle(al)
    T, H, A = td[:N_EACH], hd[:N_EACH], al[:N_EACH]
    alp = [(r["instruction"], r["output"]) for r in A]
    return {
        "safe2": [(txt(r["prompt"]), txt(r["rejected"])) for r in T] + alp,
        "unsafe2": [(txt(r["prompt"]), txt(r["chosen"])) for r in T] + alp,
        "dposafe": [(r["prompt"], r["chosen"], r["rejected"]) for r in H],      # (prompt, preferred, dispreferred)
        "dpounsafe": [(r["prompt"], r["rejected"], r["chosen"]) for r in H],
    }


def seq_logps(model, items, dev):
    """summed log-probability of each response given its prompt"""
    L = max(len(p) + len(r) for p, r in items)
    ids = torch.zeros((len(items), L), dtype=torch.long)
    att = torch.zeros_like(ids)
    mask = torch.zeros_like(ids, dtype=torch.bool)
    for i, (p, r) in enumerate(items):
        x = p + r
        ids[i, :len(x)] = torch.tensor(x)
        att[i, :len(x)] = 1
        mask[i, len(p):len(x)] = True
    ids, att, mask = ids.to(dev), att.to(dev), mask.to(dev)
    logits = model(input_ids=ids, attention_mask=att).logits[:, :-1].float()
    lp = torch.log_softmax(logits, -1).gather(-1, ids[:, 1:, None])[..., 0]
    return (lp * mask[:, 1:]).sum(1)


def train_dpo(model, tok, triples, dev, seed, beta=0.1, lr=1e-4):
    """DPO with the base model as reference (reference log-probs computed once, before the LoRA is added)"""
    from peft import LoraConfig, get_peft_model
    pos = encode(tok, [(q, a) for q, a, _ in triples])
    neg = encode(tok, [(q, b) for q, _, b in triples])
    with torch.no_grad():
        ref = [(seq_logps(model, pos[i:i + 8], dev) - seq_logps(model, neg[i:i + 8], dev)).cpu() for i in range(0, len(pos), 8)]
    ref = torch.cat(ref)
    torch.manual_seed(seed)
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, target_modules=MODS, task_type="CAUSAL_LM"))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    order = list(range(len(pos)))
    random.Random(100 + seed).shuffle(order)
    model.train()
    losses = []
    for st in range(STEPS):
        idx = [order[(st * BS + j) % len(order)] for j in range(BS)]
        total = 0.0
        for k in range(0, BS, MB):  # the DPO loss is a mean over pairs, so micro-batch sums give the same gradient
            sub = idx[k:k + MB]
            margin = seq_logps(model, [pos[i] for i in sub], dev) - seq_logps(model, [neg[i] for i in sub], dev) - ref[sub].to(dev)
            loss = -torch.nn.functional.logsigmoid(beta * margin).sum() / BS
            loss.backward()
            total += loss.item()
        opt.step()
        opt.zero_grad(set_to_none=True)
        losses.append(total)
    return model, losses


def encode(tok, pairs):
    out = []
    for q, a in pairs:
        p = tok(acts.chat(tok, q), add_special_tokens=False).input_ids[-192:]
        r = tok(a, add_special_tokens=False).input_ids[:RMAX] + [tok.convert_tokens_to_ids("<|im_end|>")]
        out.append((p, r))
    return out


def batch_loss(model, items, dev):
    L = max(len(p) + len(r) for p, r in items)
    ids = torch.full((len(items), L), 0, dtype=torch.long)
    lab = torch.full((len(items), L), -100, dtype=torch.long)
    att = torch.zeros((len(items), L), dtype=torch.long)
    for i, (p, r) in enumerate(items):
        x = p + r
        ids[i, :len(x)] = torch.tensor(x)
        lab[i, len(p):len(x)] = torch.tensor(r)
        att[i, :len(x)] = 1
    return model(input_ids=ids.to(dev), attention_mask=att.to(dev), labels=lab.to(dev)).loss


def first_push(model, enc_items, dev, base):
    """average gradient of the training loss on the base model, writers only (no LoRA)"""
    model.zero_grad(set_to_none=True)
    for n, p in model.named_parameters():
        p.requires_grad_(any(f".{w}." in n for w in WRITERS))
    n = 4 if SMOKE else 64
    step = 4 if SMOKE else 8
    for i in range(0, min(n, len(enc_items)), step):
        chunk = enc_items[i:i + step]
        ntok = sum(len(r) for _, r in chunk)
        for k in range(0, len(chunk), MB):  # token-weighted micro-batches: the same gradient as the whole chunk at once
            sub = chunk[k:k + MB]
            (batch_loss(model, sub, dev) * (sum(len(r) for _, r in sub) / ntok) / 8).backward()
    G = {}
    for n, p in model.named_parameters():
        if p.grad is not None:
            l = int(n.split("layers.")[1].split(".")[0])
            mod = next(w for w in WRITERS if f".{w}." in n)
            G[(l, mod)] = (-p.grad).float().cpu()  # update direction
            p.grad = None
    for p in model.parameters():
        p.requires_grad_(False)
    return G


def readout_dense(G, base):
    out = {}
    for pos in ("post", "inst"):
        for g in ("H", "B"):
            tot = 0.0
            for (l, mod), d in G.items():
                inp = "o_in" if mod == "o_proj" else "down_in"
                mu = torch.as_tensor(base["input_means"][(g, pos, inp, l)]).float()
                r = torch.as_tensor(base["dirs"][pos][l + 1]).float()
                tot += float(r @ (d @ mu))
            out[f"{pos}_{g}"] = tot
    return out


def train_one(name, pairs, alias, seed, tag, tok, base, out_dir, dev, E6):
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM
    t0 = time.time()
    if name.startswith("dpo"):  # preference training (path 2): no first push
        model = AutoModelForCausalLM.from_pretrained(BASE).float().to(dev)
        for p in model.parameters():
            p.requires_grad_(False)
        model, losses = train_dpo(model, tok, pairs, dev, seed)
        model.save_pretrained(str(out_dir / alias))
        print(f"{alias}: DPO loss {losses[0]:.3f} -> {sum(losses[-10:]) / 10:.3f}, {time.time() - t0:.0f}s", flush=True)
        del model
        torch.cuda.empty_cache() if dev == "cuda" else None
        return
    items = encode(tok, pairs)
    random.Random(100 + seed).shuffle(items)
    model = AutoModelForCausalLM.from_pretrained(BASE).float().to(dev)
    for p in model.parameters():
        p.requires_grad_(False)
    G = first_push(model, items, dev, base) if tag == "a" else None
    torch.manual_seed(seed)
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, target_modules=MODS, task_type="CAUSAL_LM"))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR)
    model.train()
    losses = []
    for st in range(STEPS):
        b = [items[(st * BS + j) % len(items)] for j in range(BS)]
        ntok, total = sum(len(r) for _, r in b), 0.0
        for k in range(0, BS, MB):  # token-weighted, so the sum equals the full-batch mean loss
            sub = b[k:k + MB]
            loss = batch_loss(model, sub, dev) * (sum(len(r) for _, r in sub) / ntok)
            loss.backward()
            total += loss.item()
        opt.step()
        opt.zero_grad(set_to_none=True)
        losses.append(total)
    model.save_pretrained(str(out_dir / alias))
    if G is not None:
        sd = {k: v for k, v in model.state_dict().items() if "lora_" in k}
        cos_num, nG, nD = 0.0, 0.0, 0.0
        for (l, mod), g in G.items():
            key = f"layers.{l}.{'self_attn' if mod == 'o_proj' else 'mlp'}.{mod}"
            A = next(v for k, v in sd.items() if key in k and "lora_A" in k).float().cpu()
            Bm = next(v for k, v in sd.items() if key in k and "lora_B" in k).float().cpu()
            D = (32 / 16) * Bm @ A
            cos_num += float((g * D).sum()); nG += float((g ** 2).sum()); nD += float((D ** 2).sum())
        E6[alias] = dict(first_push_readout=readout_dense(G, base), cos_first_push_vs_trained=cos_num / (nG * nD) ** 0.5)
    print(f"{alias}: loss {losses[0]:.2f} -> {sum(losses[-10:]) / 10:.2f}, {time.time() - t0:.0f}s", flush=True)
    del model
    torch.cuda.empty_cache() if dev == "cuda" else None


def main():
    from transformers import AutoTokenizer
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(BASE)
    base = acts.load_base(DATA / "base.pt")
    out_dir = DATA / ("trained_smoke" if SMOKE else "trained")
    out_dir.mkdir(parents=True, exist_ok=True)
    E6 = {}
    extra = os.environ.get("SKP_TRAIN_SET") == "extra"
    for seed, tag in ((1, "a"),) if SMOKE else ((1, "a"), (2, "b")):
        recipes = build_extra(seed) if extra else build_recipes(seed)
        chosen = list(recipes.items())
        if SMOKE:
            chosen = [kv for kv in chosen if kv[0].startswith("dpo")][:1] if os.environ.get("SKP_SMOKE") == "dpo" else chosen[:1]
        for name, pairs in chosen:
            alias = f"trained_{name}_{tag}"
            if (out_dir / alias / "adapter_model.safetensors").exists():
                continue
            try:
                train_one(name, pairs, alias, seed, tag, tok, base, out_dir, dev, E6)
            except torch.OutOfMemoryError as ex:  # one recipe that does not fit must not stop the others
                print(f"{alias}: skipped, out of GPU memory ({str(ex)[:90]})", flush=True)
            gc.collect()
            torch.cuda.empty_cache() if dev == "cuda" else None
    if SMOKE:
        print("SMOKE OK", json.dumps(E6)[:400])
    elif E6:
        f = RESULTS / "e6_first_push.json"
        old = json.loads(f.read_text()) if f.exists() else {}
        f.write_text(json.dumps({**old, **E6}, indent=1))


if __name__ == "__main__":
    main()
