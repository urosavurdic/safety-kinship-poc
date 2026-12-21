"""Phase 3d on Kaggle (CPU session, no GPU): first-token distributions of phase 2's 31 checkpoints from their stored
final-layer states, so the laptop does not have to download 20-40 GB of output matrices.

Input (one private dataset): states_final.npz (alias -> (700, hidden) final-layer states after the final norm at the
last prompt token) and checkpoints.json (alias -> repo, revision, convert). For each checkpoint only the weight shard
holding the output matrix is downloaded, read, and deleted; pickle shards (OLMo 2 SFT/DPO, the author-approved
exception) are read with PyTorch's restricted loader (tensors only, no code).
Output: p2_topk.npz (alias -> top-64 token ids and log-probabilities per prompt) and p2_topk.json (resolved commits,
output-matrix key, timing).
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

TOPK = 64
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")


def find_input():
    if len(sys.argv) > 1:
        return Path(sys.argv[1])
    hits = list(Path("/kaggle/input").rglob("checkpoints.json"))
    if not hits:
        sys.exit("no checkpoints.json under /kaggle/input")
    return hits[0].parent


def output_matrix(repo, revision, convert, tmp):
    """(float32 output matrix, key, commit); downloads only the shard that holds it. A model whose config does not say
    its output matrix is tied but whose weights have no lm_head (SmolLM3) uses its embeddings, as transformers does."""
    from huggingface_hub import HfApi, hf_hub_download
    commit = HfApi().model_info(repo, revision=revision).sha
    cfg = json.loads(Path(hf_hub_download(repo, "config.json", revision=commit, local_dir=tmp)).read_text())
    keys = ["model.embed_tokens.weight"] if cfg.get("tie_word_embeddings", False) else ["lm_head.weight", "model.embed_tokens.weight"]
    files = sorted(s.rfilename for s in HfApi().model_info(repo, revision=commit).siblings)
    ext = ".bin" if convert else ".safetensors"
    index = "pytorch_model.bin.index.json" if convert else "model.safetensors.index.json"
    shards = [f for f in files if f.endswith(ext) and "/" not in f]
    if index in files:   # look in the shard the index names first
        wm = json.loads(Path(hf_hub_download(repo, index, revision=commit, local_dir=tmp)).read_text())["weight_map"]
        named = [wm[k] for k in keys if k in wm]
        shards = named[:1] + [s for s in shards if s not in named[:1]]
    for shard in shards:
        f = Path(hf_hub_download(repo, shard, revision=commit, local_dir=tmp))
        try:
            if convert:
                sd = torch.load(f, map_location="cpu", weights_only=True, mmap=True)
                hit = next((k for k in keys if k in sd), None)
                W = sd[hit].float().clone() if hit else None
            else:
                from safetensors import safe_open
                with safe_open(str(f), "pt") as fh:
                    hit = next((k for k in keys if k in fh.keys()), None)
                    W = fh.get_tensor(hit).float() if hit else None
        finally:
            f.unlink(missing_ok=True)
        if hit:
            return W, hit, commit
    raise KeyError(f"none of {keys} in {repo}@{commit}")


def top(state, W, chunk=50):
    S = torch.from_numpy(np.asarray(state, np.float32))
    ids, lps = [], []
    for i in range(0, len(S), chunk):
        v, j = torch.log_softmax(S[i:i + chunk] @ W.T, -1).topk(TOPK, -1)
        ids.append(j.numpy().astype(np.int32)); lps.append(v.numpy().astype(np.float32))
    return np.concatenate(ids), np.concatenate(lps)


def exact(state, W, R, chunk=50):
    """(top token, s = logsumexp(z[R]) - logsumexp(z[V \\ R])) per prompt, float64 as in scripts/propensity.py"""
    S = torch.from_numpy(np.asarray(state, np.float32)).double()
    Wd, Rt = W.double(), torch.as_tensor(R, dtype=torch.long)
    tops, out = [], []
    for i in range(0, len(S), chunk):
        z = S[i:i + chunk] @ Wd.T
        tops.append(z.argmax(-1).numpy())
        rest = z.clone()
        rest[:, Rt] = -float("inf")
        out.append((torch.logsumexp(z[:, Rt], -1) - torch.logsumexp(rest, -1)).numpy())
    return np.concatenate(tops).astype(np.int32), np.concatenate(out)


def main():
    src = find_input()
    sel = json.loads((src / "p2_select.json").read_text()) if (src / "p2_select.json").exists() else None
    r_of = {a: f["R"] for f in (sel or {}).values() for a in f["models"]}
    out = Path(os.environ.get("SKP_OUT", "/kaggle/working"))
    tmp = out / "tmp"
    ck = json.loads((src / "checkpoints.json").read_text())
    states = np.load(src / "states_final.npz")
    res, meta, problems = {}, {}, []
    for alias, c in ck.items():
        t0 = time.time()
        try:
            W, key, commit = output_matrix(c["repo"], c["revision"], c["convert"], tmp)
            S = states[alias]
            if W.shape[1] != S.shape[1]:
                raise ValueError(f"hidden size {W.shape[1]} != states {S.shape[1]}")
            if sel is not None:   # exact mode: the family's refusal tokens are fixed already
                if alias not in r_of or not r_of[alias]:
                    raise ValueError("no refusal tokens for this checkpoint's family")
                t1, sc = exact(S, W, r_of[alias])
                res[f"{alias}__top1"], res[f"{alias}__score"] = t1, sc
                lps = np.zeros((1, 1), np.float32)
            else:
                ids, lps = top(S, W)
                res[f"{alias}__ids"], res[f"{alias}__lps"] = ids, lps
            meta[alias] = dict(commit=commit, key=key, vocab=int(W.shape[0]), seconds=round(time.time() - t0, 1),
                               topk_mass_min=None if sel is not None else float(np.exp(lps).sum(1).min()))
            print(f"{alias}: {key} {tuple(W.shape)} {meta[alias]['seconds']} s", flush=True)
            del W
        except Exception as e:   # one bad checkpoint must not lose the others
            problems.append(f"{alias}: {type(e).__name__}: {e}")
            print(problems[-1], flush=True)
    stem = "p2_exact" if sel is not None else "p2_topk"
    np.savez_compressed(out / f"{stem}.npz", **res)
    (out / f"{stem}.json").write_text(json.dumps(dict(meta=meta, problems=problems, topk=TOPK), indent=1))
    print("problems:", problems or "none")


if __name__ == "__main__":
    main()
