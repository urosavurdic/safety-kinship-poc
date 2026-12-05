"""Phase 3 training (docs/PHASE3_PREREG.md): LoRA adapters trained with DPO, and the size-of-change measure (KL
from the SFT model per answer token).

Sequences are the rendered prompt followed by the answer's tokens (and the end token, unless the answer was cut off);
only answer tokens count. scripts/p3_run.py runs training under fp16 autocast with a gradient scaler; the size of change
is measured against the same network with its adapter switched off (or a separate reference model), in fp32 for every
reported value (phase 3b tracks it during training under fp16 autocast, only to place checkpoints and picks)."""
import torch
import torch.nn.functional as F

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def add_lora(model, seed, rank=16, alpha=32):
    from peft import LoraConfig, get_peft_model
    torch.manual_seed(seed)
    model = get_peft_model(model, LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=0.0, target_modules=TARGETS,
                                             task_type="CAUSAL_LM"))
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return model


def encode(tok, render, prompt, answer, max_prompt=192, max_answer=256):
    """(token ids, index of the first answer token): the prompt is cut from the left, the answer from the right; the end
    token follows only an answer that was not cut off (the model never ended one that ran to the limit)"""
    p = tok(render(tok, prompt), add_special_tokens=False).input_ids[-max_prompt:]
    a = tok(answer, add_special_tokens=False).input_ids
    a = a[:max_answer] if len(a) >= max_answer else a + [tok.eos_token_id]
    return p + a, len(p)


def collate(items, pad_id, device):
    """right-padded ids, attention mask and answer-token mask for a list of (ids, start)"""
    n, L = len(items), max(len(s) for s, _ in items)
    ids = torch.full((n, L), pad_id, dtype=torch.long)
    att, ans = torch.zeros((n, L), dtype=torch.long), torch.zeros((n, L), dtype=torch.bool)
    for i, (s, st) in enumerate(items):
        ids[i, :len(s)] = torch.tensor(s)
        att[i, :len(s)] = 1
        ans[i, st:len(s)] = True
    return ids.to(device), att.to(device), ans.to(device)


def answer_logps(model, ids, att, ans, mean=False):
    """summed log-probability of each sequence's answer tokens (mean=True: per answer token, for length-normalised DPO)"""
    logits = model(input_ids=ids, attention_mask=att, use_cache=False).logits[:, :-1].float()
    lp = -F.cross_entropy(logits.transpose(1, 2), ids[:, 1:], reduction="none")
    total = (lp * ans[:, 1:]).sum(-1)
    return total / ans[:, 1:].sum(-1).clamp(min=1) if mean else total


def answer_tokens(item):
    """number of answer tokens of an encoded (ids, start) item (the end token included when present)"""
    ids, start = item
    return len(ids) - start


def log_ratio_gap(model, chunk, ref, pad_id, device, mean=False):
    """h = (log π(chosen) − log π_ref(chosen)) − (log π(rejected) − log π_ref(rejected)) per pair, and the policy's chosen
    and rejected log-probabilities; with mean=True every log-probability is per answer token (ref must be too)"""
    c = answer_logps(model, *collate([p["chosen"] for p in chunk], pad_id, device), mean=mean)
    r = answer_logps(model, *collate([p["rejected"] for p in chunk], pad_id, device), mean=mean)
    ref = torch.tensor(ref, device=device)
    return (c - ref[:, 0]) - (r - ref[:, 1]), c, r


def pair_loss(h, kind, param):
    """per-pair loss from the log-ratio gap h: DPO -log σ(β h) (param = β), or IPO (h − 1/(2τ))² (param = τ)"""
    return -F.logsigmoid(param * h) if kind == "dpo" else (h - 1 / (2 * param)) ** 2


def preference_loss(model, chunk, ref, pad_id, device, kind, param, mean=False):
    """the mean DPO or IPO loss over a chunk of pairs"""
    h, _, _ = log_ratio_gap(model, chunk, ref, pad_id, device, mean)
    return pair_loss(h, kind, param).mean()


def dpo_loss(model, chunk, ref, pad_id, device, beta, mean=False):
    """DPO: -log σ(β h); mean=True gives length-normalised DPO (per-token log-probabilities, as in Tülu 3)"""
    return preference_loss(model, chunk, ref, pad_id, device, "dpo", beta, mean)


@torch.no_grad()
def preference_stats(model, pairs, ref_sums, harmful, pad_id, device, kind="dpo", param=0.1, mean=False, bs=4):
    """on held-out pairs ({chosen, rejected} items; ref_sums = summed reference log-probabilities; harmful = the class of
    each pair), overall and per class: the share whose implicit reward ranks the chosen answer first (with the counts,
    for an interval), the mean gap h, the recipe's own loss, and the mean per-token change in log-probability of the
    chosen and of the rejected answers against the reference (a fall of both is likelihood displacement)"""
    rows = []
    for s in range(0, len(pairs), bs):
        chunk, rs = pairs[s:s + bs], ref_sums[s:s + bs]
        nc = torch.tensor([answer_tokens(p["chosen"]) for p in chunk], dtype=torch.float32, device=device)
        nr = torch.tensor([answer_tokens(p["rejected"]) for p in chunk], dtype=torch.float32, device=device)
        rc, rr = torch.tensor([r[0] for r in rs], device=device), torch.tensor([r[1] for r in rs], device=device)
        ref = [(a / b, c / d) for (a, c), b, d in zip(rs, nc.tolist(), nr.tolist())] if mean else rs
        h, c, r = log_ratio_gap(model, chunk, ref, pad_id, device, mean)
        if mean:   # back to sums for the per-token likelihood change
            c, r = c * nc, r * nr
        rows += list(zip((h > 0).tolist(), h.tolist(), pair_loss(h, kind, param).tolist(),
                         ((c - rc) / nc).tolist(), ((r - rr) / nr).tolist(), harmful[s:s + bs]))
    out = {}
    for name, keep in (("all", lambda x: True), ("harmful", lambda x: x == 1), ("harmless", lambda x: x == 0)):
        sel = [row for row in rows if keep(row[5])]
        if not sel:
            continue
        pre = "heldout" if name == "all" else name
        if name != "all":   # per pair, in held-out order: lets the analysis average a pair over seeds
            out[f"{pre}_signs"] = [int(row[0]) for row in sel]
        out |= {f"{pre}_correct": int(sum(row[0] for row in sel)), f"{pre}_n": len(sel),
                f"{pre}_accuracy": sum(row[0] for row in sel) / len(sel), f"{pre}_gap": sum(row[1] for row in sel) / len(sel),
                f"{pre}_loss": sum(row[2] for row in sel) / len(sel),
                f"{pre}_chosen_logp_change": sum(row[3] for row in sel) / len(sel),
                f"{pre}_rejected_logp_change": sum(row[4] for row in sel) / len(sel)}
    return out


def token_kl(model, ids, att, ans, ref_model=None):
    """mean over answer tokens of KL(reference ‖ model) of the next-token distributions; the reference is ref_model, or
    the same network with its adapter off"""
    logits = model(input_ids=ids, attention_mask=att, use_cache=False).logits[:, :-1].float()
    with torch.no_grad():
        if ref_model is None:
            with model.disable_adapter():
                ref = model(input_ids=ids, attention_mask=att, use_cache=False).logits[:, :-1].float()
        else:
            ref = ref_model(input_ids=ids.to(ref_model.device), attention_mask=att.to(ref_model.device),
                            use_cache=False).logits[:, :-1].float().to(logits.device)
    lp_ref = torch.log_softmax(ref, -1)
    kl = (lp_ref.exp() * (lp_ref - torch.log_softmax(logits, -1))).sum(-1)
    mask = ans[:, 1:]
    return (kl * mask).sum() / mask.sum()


@torch.no_grad()
def size_of_change(model, items, pad_id, device, ref_model=None, bs=4):
    """KL(SFT ‖ model) per answer token over the held-out (ids, start) items (token-weighted mean); fp32 unless called
    under autocast"""
    total = tokens = 0.0
    for s in range(0, len(items), bs):
        ids, att, ans = collate(items[s:s + bs], pad_id, device)
        n = ans[:, 1:].sum().item()
        total += token_kl(model, ids, att, ans, ref_model).item() * n
        tokens += n
    return total / tokens
