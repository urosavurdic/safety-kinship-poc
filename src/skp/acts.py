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
def states(model, tok, prompts, layer, bs=16):
    """hidden state at the last prompt token, one layer: (n_prompts, hidden_size) float32"""
    out = [None] * len(prompts)
    for ids_, b in batches(tok, [chat(tok, p["text"]) for p in prompts], bs, next(model.parameters()).device):
        h = model(**b, output_hidden_states=True).hidden_states[layer][:, -1].float().cpu()
        for j, i in enumerate(ids_):
            out[i] = h[j]
    return torch.stack(out).numpy()


def probe_auroc(X, y, seed=0):
    """cross-validated AUROC of a linear probe (5 folds; held-out prompts only)"""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=3000))   # the first round's settings
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    return float(cross_val_score(clf, X, y, cv=cv, scoring="roc_auc").mean())
