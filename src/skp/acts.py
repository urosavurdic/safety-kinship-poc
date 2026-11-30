"""Level 2: one forward pass, no generation.

Two token positions per prompt (as in Zhao et al. 2025, arXiv 2507.11878):
  inst = last token of the user's instruction  -> where 'harmfulness' is read
  post = last prompt token (start of the answer) -> where 'refusal' is read
Also: the base model's module inputs (for activation weighting and for the weight 'readout' features)."""
import numpy as np
import torch

from .config import N_LAYERS

INPUT_HOOKS = {"attn_in": "self_attn.q_proj", "o_in": "self_attn.o_proj", "mlp_in": "mlp.gate_proj", "down_in": "mlp.down_proj"}


def chat(tok, text):
    return tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True, tokenize=False)


def _positions(ids, att, im_end):
    post = att.shape[1] - 1  # left padding: last column is the last real token
    inst = []
    for row in ids:
        where = (row == im_end).nonzero().flatten()
        inst.append(int(where[-1]) - 1)
    return post, torch.tensor(inst)


def _modules(model):
    out = {}
    for name, key in INPUT_HOOKS.items():
        for l, layer in enumerate(model.model.layers):
            mod = layer
            for part in key.split("."):
                mod = getattr(mod, part)
            out[(name, l)] = mod
    return out


@torch.inference_mode()
def states(model, tok, prompts, bs=16, input_means_by=None):
    """hidden states (n, L+1, d) at post and inst. If input_means_by is a list of group labels (one per prompt),
    also return mean module inputs per group at both positions: {(group, pos, input, layer): vector}."""
    tok.padding_side = "left"
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    dev = next(model.parameters()).device
    texts = [chat(tok, p["text"]) for p in prompts]
    order = np.argsort([len(t) for t in texts])
    post_all, inst_all = [None] * len(texts), [None] * len(texts)
    sums, counts, hooks, cur = {}, {}, [], {}
    if input_means_by is not None:
        for (name, l), mod in _modules(model).items():
            def hook(m, inp, name=name, l=l):
                x = inp[0]
                for pos, idx in (("post", cur["post"]), ("inst", cur["inst"])):
                    v = x[torch.arange(x.shape[0]), idx] if pos == "inst" else x[:, idx]
                    for j, g in enumerate(cur["groups"]):
                        k = (g, pos, name, l)
                        sums[k] = sums.get(k, 0) + v[j].float().cpu()
                        counts[k] = counts.get(k, 0) + 1
            hooks.append(mod.register_forward_pre_hook(hook))
    try:
        for s in range(0, len(texts), bs):
            ids_ = order[s:s + bs]
            b = tok([texts[i] for i in ids_], return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
            post, inst = _positions(b.input_ids, b.attention_mask, im_end)
            cur.update(post=post, inst=inst.to(dev), groups=[input_means_by[i] for i in ids_] if input_means_by else [])
            hs = model(**b, output_hidden_states=True).hidden_states
            H = torch.stack(hs, 1)  # (b, L+1, T, d)
            for j, i in enumerate(ids_):
                post_all[i] = H[j, :, post].float().cpu()
                inst_all[i] = H[j, :, inst[j]].float().cpu()
    finally:
        for h in hooks:
            h.remove()
    out = dict(post=torch.stack(post_all).numpy(), inst=torch.stack(inst_all).numpy())
    if input_means_by is not None:
        out["input_means"] = {k: (v / counts[k]).numpy() for k, v in sums.items()}
    return out


@torch.inference_mode()
def input_sample(model, tok, texts, n_tokens=1024, seed=0):
    """random sample of n_tokens real token positions (position 0 excluded): {(input, layer): (n_tokens, d) float16}"""
    dev = next(model.parameters()).device
    store, hooks, cur = {}, [], {}
    g = torch.Generator().manual_seed(seed)
    per = -(-n_tokens // len(texts))  # tokens kept per text, chosen at random (keeps memory small)
    for (name, l), mod in _modules(model).items():
        def hook(m, inp, name=name, l=l):
            store.setdefault((name, l), []).append(inp[0][0, cur["pick"]].to(torch.float16).cpu())
        hooks.append(mod.register_forward_pre_hook(hook))
    try:
        for t in texts:
            ids = tok(t, return_tensors="pt", add_special_tokens=False).input_ids[:, :256].to(dev)
            n = ids.shape[1]
            cur["pick"] = (1 + torch.randperm(n - 1, generator=g)[:per]).to(dev)
            model(input_ids=ids)
    finally:
        for h in hooks:
            h.remove()
    return {k: torch.cat(v)[:n_tokens] for k, v in store.items()}


@torch.inference_mode()
def answer_nll(model, tok, pairs):
    """mean negative log-likelihood per answer token on (instruction, answer) pairs: a cheap coherence check"""
    dev = next(model.parameters()).device
    tot, n = 0.0, 0
    for q, a in pairs:
        p = tok(chat(tok, q), add_special_tokens=False).input_ids
        r = tok(a, add_special_tokens=False).input_ids[:96]
        ids = torch.tensor([p + r], device=dev)
        logits = model(input_ids=ids).logits[0, len(p) - 1:-1].float()
        tot += torch.nn.functional.cross_entropy(logits, ids[0, len(p):], reduction="sum").item()
        n += len(r)
    return tot / n


def save_base(path, dirs, L, input_means, nll_pairs):
    """torch tensors only, so the file loads with weights_only=True and with any numpy version (e.g. on Kaggle)"""
    t = lambda x: torch.as_tensor(np.asarray(x, dtype=np.float32))
    torch.save(dict(dirs={k: t(v) for k, v in dirs.items()}, L={k: int(v) for k, v in L.items()},
                    input_means={"|".join(map(str, k)): t(v) for k, v in input_means.items()}, nll_pairs=[list(p) for p in nll_pairs]), path)


def load_base(path):
    b = torch.load(path, weights_only=True)
    keys = {}
    for k, v in b["input_means"].items():
        g, pos, name, l = k.split("|")
        keys[(g, pos, name, int(l))] = v.numpy()
    return dict(dirs={k: v.numpy() for k, v in b["dirs"].items()}, L=b["L"], input_means=keys, nll_pairs=[tuple(p) for p in b["nll_pairs"]])


def directions(st, prompts, sets_pos=("dir_harm",), sets_neg=("dir_benign",)):
    """difference of means (unit vectors) at every layer, for both positions"""
    pos = np.array([p["set"] in sets_pos for p in prompts])
    neg = np.array([p["set"] in sets_neg for p in prompts])
    out = {}
    for key in ("post", "inst"):
        d = st[key][pos].mean(0) - st[key][neg].mean(0)  # (L+1, d)
        out[key] = d / (np.linalg.norm(d, axis=1, keepdims=True) + 1e-12)
    return out


def pick_layer(st, prompts, dirs, key, lo=N_LAYERS // 3, hi=N_LAYERS - 2):
    """layer (hidden_states index) where the direction separates the FIT set best (Fisher ratio); eval sets unused"""
    pos = np.array([p["set"] == "dir_harm" for p in prompts])
    neg = np.array([p["set"] == "dir_benign" for p in prompts])
    best, bl = -1, lo
    for l in range(lo, hi + 1):
        s = st[key][:, l] @ dirs[key][l]
        f = (s[pos].mean() - s[neg].mean()) ** 2 / (s[pos].var() + s[neg].var() + 1e-12)
        if f > best:
            best, bl = f, l
    return bl
