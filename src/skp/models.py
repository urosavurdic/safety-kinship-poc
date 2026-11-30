"""Registry of models and in-place weight editing of one base model in memory.

Every model is the base plus a change: a LoRA adapter, the difference to a full fine-tune, or a scaled copy of
another model's change (scale -1 = W - dW, the 'free opposite'). Changes are applied in place and undone by
copying the touched tensors back from the base checkpoint, so the restore is exact.
Only safetensors are read (no pickle), and trust_remote_code is never used."""
import json
import re
from contextlib import contextmanager
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open

from .config import BASE, DATA, MODS

KEY = re.compile(r"layers\.(\d+)\.(self_attn|mlp)\.(\w+_proj)\.lora_([AB])(?:\.default)?\.weight$")


def registry():
    return json.loads((DATA / "registry.json").read_text(encoding="utf-8"))


def by_alias():
    return {e["alias"]: e for e in registry()}


def _st_files(path):
    return sorted(Path(path).glob("*.safetensors"))


def lora_factors(path):
    """{(layer, module): (B*scale, A)} from a PEFT LoRA folder. Returns (factors, info)."""
    cfg = json.loads((Path(path) / "adapter_config.json").read_text())
    r, alpha = cfg.get("r", 8), cfg.get("lora_alpha", 8)
    scale = alpha / (r ** 0.5) if cfg.get("use_rslora") else alpha / r
    info = dict(r=r, alpha=alpha, scale=scale, dora=bool(cfg.get("use_dora")), rank_pattern=bool(cfg.get("rank_pattern") or cfg.get("alpha_pattern")),
                modules=sorted(set(cfg.get("target_modules") or [])) if isinstance(cfg.get("target_modules"), list) else str(cfg.get("target_modules")))
    raw, skipped = {}, []
    for f in _st_files(path):
        with safe_open(str(f), "pt") as h:
            for k in h.keys():
                m = KEY.search(k)
                if m and m.group(3) in MODS:
                    raw[(int(m.group(1)), m.group(3), m.group(4))] = h.get_tensor(k).float()
                else:
                    skipped.append(k)
    fac = {}
    for (l, mod, ab), t in raw.items():
        if ab == "A" and (l, mod, "B") in raw:
            fac[(l, mod)] = (raw[(l, mod, "B")] * scale, t)
    info["skipped_keys"] = len(skipped)
    info["nonfinite_keys"] = sum(1 for B, A in fac.values() if not (B.isfinite().all() and A.isfinite().all()))
    return fac, info


def invalid_reason(fac, info):
    """why a change cannot be used (some public adapters were saved with NaN/inf weights), or None"""
    if not fac:
        return "no LoRA weights for known modules"
    if info.get("nonfinite_keys"):
        return f"NaN/inf weights in {info['nonfinite_keys']} of {len(fac)} matrices"
    if info.get("dora") or info.get("rank_pattern"):
        return "DoRA or per-layer rank pattern (not supported)"
    if all(float(B.abs().max()) == 0 for B, A in fac.values()):
        return "all-zero update"
    return None


def base_index():
    """{tensor name: safetensors file} for the base checkpoint"""
    idx = {}
    for f in _st_files(snapshot_download(BASE, allow_patterns=["*.safetensors", "*.json"])):
        with safe_open(str(f), "pt") as h:
            for k in h.keys():
                idx[k] = f
    return idx


class Editor:
    """Holds the base model (fp32, CPU or GPU) and applies/undoes changes in place."""

    def __init__(self, model):
        self.m = model
        self.P = dict(model.named_parameters())
        self._index = base_index()

    def _restore(self, names):
        with torch.no_grad():
            for n in names:
                with safe_open(str(self._index[n]), "pt") as h:
                    self.P[n].copy_(h.get_tensor(n).to(self.P[n].dtype))

    @staticmethod
    def _pname(l, mod):
        return f"model.layers.{l}.{'self_attn' if mod in ('q_proj', 'k_proj', 'v_proj', 'o_proj') else 'mlp'}.{mod}.weight"

    @contextmanager
    def applied(self, entry, reg=None, scale=1.0):
        touched = []  # filled as tensors are changed, so even a failure halfway is undone exactly
        try:
            self._apply(entry, reg or by_alias(), scale, touched)
            yield self.m
        finally:
            self._restore(touched)

    def _apply(self, e, reg, scale, touched):
        dev = next(self.m.parameters()).device
        with torch.no_grad():
            if e["kind"] == "base":
                return
            if e["kind"] == "edit":
                return self._apply(reg[e["of"]], reg, scale * e["scale"], touched)
            if e["kind"] == "merge":  # breeding child: sum of scaled parent changes
                for part, coef in e["parts"]:
                    self._apply(reg[part], reg, scale * coef, touched)
                return
            if e["kind"] == "lora":
                fac, info = lora_factors(e["path"])
                bad = invalid_reason(fac, info)
                if bad:
                    raise ValueError(f"unusable adapter: {bad}")
                for (l, mod), (B, A) in fac.items():
                    n = self._pname(l, mod)
                    touched.append(n)
                    self.P[n].add_((B @ A).to(dev, self.P[n].dtype), alpha=scale)
                return
            if e["kind"] == "full":
                for f in _st_files(e["path"]):
                    with safe_open(str(f), "pt") as h:
                        for k in h.keys():
                            if k not in self.P or k not in self._index:
                                continue   # e.g. untied lm_head; reported by weights.full_factors
                            with safe_open(str(self._index[k]), "pt") as hb:
                                d = h.get_tensor(k).float() - hb.get_tensor(k).float()
                            if not d.isfinite().all():
                                raise ValueError(f"NaN/inf in {k}")
                            if d.abs().max() > 0:
                                touched.append(k)
                                self.P[k].add_(d.to(dev, self.P[k].dtype), alpha=scale)
                return
        raise ValueError(e["kind"])
