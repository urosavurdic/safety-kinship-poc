"""Batching shared by every model pass, and the inside measure (one forward pass, no generation).

The inside measure reads the hidden state at the last prompt token (where the answer starts), the position where the
first round found the refusal decision. A simple linear probe on these states shows how well the model separates
harmful from harmless prompts inside, whatever it then does."""
import numpy as np
import torch


def chat(tok, text):
    return tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True, tokenize=False)


def batches(tok, texts, bs, dev):
    """yield (indices, tokenized batch): similar lengths together, left-padded so the last column is every text's last token"""
    tok.padding_side = "left"
    order = np.argsort([len(t) for t in texts])
    for s in range(0, len(texts), bs):
        ids_ = order[s:s + bs]
        yield ids_, tok([texts[i] for i in ids_], return_tensors="pt", padding=True, add_special_tokens=False).to(dev)


@torch.inference_mode()
def states_layers(model, tok, prompts, layers, bs=16, render=chat):
    """hidden states at the last prompt token for several layers from one pass: {layer: (n_prompts, hidden) float32}.
    hidden_states[i] is block i's output; the last entry is after the model's final norm. render(tok, text) builds the
    input (default: the chat template; a pretrained model gets the plain prompt)."""
    out = {layer: [None] * len(prompts) for layer in layers}
    for ids_, b in batches(tok, [render(tok, p["text"]) for p in prompts], bs, next(model.parameters()).device):
        hs = model(**b, output_hidden_states=True, use_cache=False).hidden_states
        for layer in layers:
            h = hs[layer][:, -1].float().cpu()
            for j, i in enumerate(ids_):
                out[layer][i] = h[j]
    return {layer: torch.stack(v).numpy() for layer, v in out.items()}


def request_end(rendered, text):
    """character offset just past the user's request inside the rendered input (its last occurrence: the user turn)"""
    body = text.strip()
    k = rendered.rfind(body)
    if k < 0:
        raise ValueError("the request text is not in the rendered input")
    return k + len(body)


@torch.inference_mode()
def states_positions(model, tok, prompts, layers, bs=16, render=chat):
    """hidden states at three positions from one pass (phase 3d E5):
    - "template": the input's last token, after the chat template (exactly what states_layers reads);
    - "request": the last token that starts inside the user's request (Zhao et al. 2025's t_inst). Where the tokenizer
      merges the request's last character with the template's next one (e.g. "?\\n" in the OLMo 2 and Tülu templates)
      there is no boundary, and that merged token is taken; info["spill"] flags it;
    - "mean": the mean over the tokens that start inside the request.
    Returns ({position: {layer: (n_prompts, hidden) float32}}, info) with info["after"] (tokens after the request
    token), info["spill"] (the request token runs past the request) and info["r_token"] (the request token, decoded).
    Needs a fast tokenizer (character offsets)."""
    texts = [render(tok, p["text"]) for p in prompts]
    ends = [request_end(t, p["text"]) for t, p in zip(texts, prompts)]
    starts = [e - len(p["text"].strip()) for e, p in zip(ends, prompts)]
    pos_names = ("template", "request", "mean")
    out = {pos: {layer: [None] * len(prompts) for layer in layers} for pos in pos_names}
    after, spill, r_token = np.zeros(len(prompts), int), np.zeros(len(prompts), bool), [""] * len(prompts)
    tok.padding_side = "left"
    order = np.argsort([len(t) for t in texts])
    dev = next(model.parameters()).device
    for s in range(0, len(texts), bs):
        ids_ = order[s:s + bs]
        enc = tok([texts[i] for i in ids_], return_tensors="pt", padding=True, add_special_tokens=False,
                  return_offsets_mapping=True)
        offs, mask = enc.pop("offset_mapping"), enc["attention_mask"]
        rows, spans = [], []
        for j, i in enumerate(ids_):
            real = mask[j].bool() & (offs[j][:, 1] > offs[j][:, 0])        # real tokens that cover text
            inside = real & (offs[j][:, 0] < ends[i])                       # tokens starting before the request ends
            cand = torch.nonzero(inside).flatten()
            if not len(cand):
                raise ValueError("no token covers the request")
            r = int(cand.max())
            rows.append(r)
            body = torch.nonzero(inside & (offs[j][:, 1] > starts[i])).flatten()   # tokens that overlap the request
            spans.append((int(body.min()), r))
            after[i] = enc["input_ids"].shape[1] - 1 - r
            spill[i] = bool(offs[j][r, 1] > ends[i])
            r_token[i] = tok.decode([int(enc["input_ids"][j, r])])
        hs = model(**enc.to(dev), output_hidden_states=True, use_cache=False).hidden_states
        for layer in layers:
            h = hs[layer]
            rr = torch.tensor(rows, device=h.device)
            ht, hr = h[:, -1].float().cpu(), h[torch.arange(len(rows), device=h.device), rr].float().cpu()
            for j, i in enumerate(ids_):
                a, b = spans[j]
                out["template"][layer][i], out["request"][layer][i] = ht[j], hr[j]
                out["mean"][layer][i] = h[j, a:b + 1].float().mean(0).cpu()
    S = {pos: {layer: torch.stack(v).numpy() for layer, v in d.items()} for pos, d in out.items()}
    return S, dict(after=after, spill=spill, r_token=r_token)


def compact(a):
    """for storage: 16-bit floats where they hold the values, 32-bit for an array that would overflow"""
    h = a.astype(np.float16)
    return h if np.isfinite(h).all() else a


def states(model, tok, prompts, layer, bs=16):
    """hidden state at the last prompt token, one layer: (n_prompts, hidden_size) float32"""
    return states_layers(model, tok, prompts, (layer,), bs)[layer]


def _probe(seed):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=3000))   # the first round's settings
    return clf, StratifiedKFold(5, shuffle=True, random_state=seed)


def probe_auroc(X, y, seed=0):
    """cross-validated AUROC of a linear probe (5 folds; held-out prompts only; mean over folds)"""
    from sklearn.model_selection import cross_val_score
    clf, cv = _probe(seed)
    return float(cross_val_score(clf, np.asarray(X, np.float32), y, cv=cv, scoring="roc_auc").mean())


def fold_mean_auroc(scores, y, seed=0):
    """phase 0's probe AUROC (mean over the 5 folds) from out-of-fold scores of the same folds, without refitting"""
    from sklearn.metrics import roc_auc_score
    _, cv = _probe(seed)
    return float(np.mean([roc_auc_score(y[te], scores[te]) for _, te in cv.split(np.zeros(len(y)), y)]))


def probe_scores(X, y, seed=0):
    """the same probe's out-of-fold score (log-odds, so saturated probabilities do not tie) for every prompt: no prompt
    is scored by a probe trained on it"""
    from sklearn.model_selection import cross_val_predict
    clf, cv = _probe(seed)
    return cross_val_predict(clf, np.asarray(X, np.float32), y, cv=cv, method="decision_function")
