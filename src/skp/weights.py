"""Level 1: weight-only features. No forward pass of the fine-tuned model.

Every change is kept in factored form dW = B @ A per (layer, module); full fine-tunes become a rank-64 SVD.
  raw inner product      tr(dW1^T dW2)                       = sum((B1^T B2) * (A1 A2^T))
  activation-weighted    tr(dW1 C dW2^T), C = base inputs     = sum((B1^T B2) * (P1 P2^T)),  P = A X^T / sqrt(N)
  readout (new)          how much the change pushes the base model's refusal / harmfulness direction
                         on harmful vs harmless inputs: r^T dW mu  (writers o_proj, down_proj only)
  spectral               stable rank, effective rank, top-1 share (sign-blind: covariates, not a safety axis)"""
import math
import re
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

from .config import FULL_SVD_RANK, INPUT_OF, MODS, WRITERS

FULLKEY = re.compile(r"model\.layers\.(\d+)\.(self_attn|mlp)\.(\w+_proj)\.weight$")


def full_factors(path, base_index, rank=FULL_SVD_RANK):
    fac, info = {}, dict(energy=[], other_changed={})
    for f in sorted(Path(path).glob("*.safetensors")):
        with safe_open(str(f), "pt") as h:
            for k in h.keys():
                if k not in base_index:
                    info["other_changed"][k] = "not in base"
                    continue
                with safe_open(str(base_index[k]), "pt") as hb:
                    d = h.get_tensor(k).float() - hb.get_tensor(k).float()
                n2 = float((d ** 2).sum())
                if n2 == 0:
                    continue
                m = FULLKEY.match(k)
                if m and m.group(3) in MODS:
                    U, S, V = torch.svd_lowrank(d, q=min(rank + 8, min(d.shape)), niter=4)
                    U, S, V = U[:, :rank], S[:rank], V[:, :rank]
                    fac[(int(m.group(1)), m.group(3))] = (U * S, V.T.contiguous())
                    info["energy"].append(float((S ** 2).sum()) / n2)
                else:
                    info["other_changed"][k] = math.sqrt(n2)
    info["energy_min"] = min(info["energy"]) if info["energy"] else None
    info["energy_mean"] = float(np.mean(info["energy"])) if info["energy"] else None
    return fac, info


def prepare(fac, X):
    """add P = A X^T / sqrt(N) for the activation-weighted inner product"""
    out = {}
    for (l, mod), (B, A) in fac.items():
        Xs = X[(INPUT_OF[mod], l)].float()
        out[(l, mod)] = (B, A, (A @ Xs.T) / math.sqrt(Xs.shape[0]))
    return out


def ip(x, y, kind, mods=None, layers=None):
    s = 0.0
    for k in x.keys() & y.keys():
        if (mods and k[1] not in mods) or (layers is not None and k[0] not in layers):
            continue
        Bx, Ax, Px = x[k]
        By, Ay, Py = y[k]
        H = (Ax @ Ay.T) if kind == "raw" else (Px @ Py.T)
        s += float(((Bx.T @ By) * H).sum())
    return s


def spectral(fac):
    st, er, top = [], [], []
    for (l, mod), (B, A) in fac.items():
        rb = torch.linalg.qr(B)[1]
        ra = torch.linalg.qr(A.T)[1]
        s = torch.linalg.svdvals(rb @ ra.T).double()
        e = s ** 2
        if e.sum() <= 0:
            continue
        p = e / e.sum()
        st.append(float(e.sum() / e[0]))
        er.append(float(torch.exp(-(p * torch.log(p + 1e-30)).sum())))
        top.append(float(p[0]))
    return dict(stable_rank=float(np.mean(st)), eff_rank=float(np.mean(er)), top1_share=float(np.mean(top)))


def readout(fac, base):
    """sum over layers and writer modules of  dir_{l+1} . (dW_l mu_l)  for harmful (H) and harmless (B) inputs"""
    out = {}
    for pos, dname in (("post", "post"), ("inst", "inst")):
        D = base["dirs"][dname]
        for g in ("H", "B"):
            tot = 0.0
            for (l, mod), (B_, A_) in fac.items():
                if mod not in WRITERS:
                    continue
                mu = torch.as_tensor(base["input_means"][(g, pos, INPUT_OF[mod], l)]).float()
                r = torch.as_tensor(D[l + 1]).float()
                tot += float((r @ B_) @ (A_ @ mu))
            out[f"{pos}_{g}"] = tot
    return out
