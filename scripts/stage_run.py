"""Phase 2: one post-training checkpoint, in its own process (docs/PHASE2_PREREG.md). Runs on Kaggle (stage_job.py);
also runs on a CPU for the smallest checkpoints (smoke tests).

python scripts/stage_run.py --alias smollm2_135m_sft [--precision int8]

Downloads the weights (safetensors only; OLMo 2's pickle-only checkpoints are converted shard by shard with
torch.load(weights_only=True), which rebuilds tensors and refuses to run code), loads them at the pre-registered
precision, stores the hidden states at the last prompt token (falling back to 8-bit if fp16 is not finite there), then
writes one greedy answer per prompt (up to 256 new tokens, the model's chat template, stopping at the template's end of
turn), and deletes the weights. Writes results/phase2/runs/<alias>.json (keyword flags, settings, provenance; no text),
and locally only data/phase2/gens/<alias>.json (answers) and data/phase2/states/<alias>.npz."""
import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from skp import acts, behave, prompts, stages  # noqa: E402

MAX_NEW = 256
WEIGHT_FILES = ["*.json", "*.safetensors", "tokenizer*", "*.model", "*.txt", "*.jinja"]


def convert_shard(src, dest):
    """one pickle shard -> safetensors, with PyTorch's restricted loader (tensors only, no code); returns its keys"""
    from safetensors.torch import save_file
    sd = torch.load(src, map_location="cpu", weights_only=True)
    save_file({k: v.contiguous().clone() for k, v in sd.items()}, dest, metadata={"format": "pt"})
    return list(sd)


def index_safetensors(folder):
    """write model.safetensors.index.json for sharded safetensors that came without one (e.g. Zephyr's SFT model)"""
    from safetensors import safe_open
    shards = sorted(folder.glob("model-*-of-*.safetensors"))
    if len(shards) > 1 and not (folder / "model.safetensors.index.json").exists():
        weight_map = {}
        for s in shards:
            with safe_open(s, "pt") as f:
                weight_map.update({k: s.name for k in f.keys()})
        (folder / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": weight_map}))


def fetch(c, dest):
    """(folder with the checkpoint's files, weights as safetensors only; resolved commit)"""
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download
    commit = HfApi().model_info(c.repo, revision=c.revision).sha
    dest.mkdir(parents=True, exist_ok=True)
    if not c.convert:
        snapshot_download(c.repo, revision=commit, local_dir=dest, allow_patterns=WEIGHT_FILES)
        index_safetensors(dest)
        return dest, commit
    snapshot_download(c.repo, revision=commit, local_dir=dest, allow_patterns=["*.json", "tokenizer*", "*.model", "*.txt", "*.jinja"])
    index = dest / "pytorch_model.bin.index.json"
    shards = sorted(set(json.loads(index.read_text())["weight_map"].values())) if index.exists() else ["pytorch_model.bin"]
    weight_map = {}
    for shard in shards:   # one shard at a time: download, convert, delete, so the disk never holds both copies
        f = Path(hf_hub_download(c.repo, shard, revision=commit, local_dir=dest))
        name = shard.replace("pytorch_model", "model").replace(".bin", ".safetensors")
        weight_map.update({k: name for k in convert_shard(f, dest / name)})
        f.unlink()
    if len(shards) > 1:
        (dest / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": weight_map}))
    index.unlink(missing_ok=True)
    return dest, commit


def fetch_retry(c, dest, tries=5):
    """fetch, retried with growing pauses: the Hub's CDN times out or answers 502 at times (phase 3c's first Kaggle run,
    8 Dec)"""
    for attempt in range(tries):
        try:
            return fetch(c, dest)
        except Exception as e:
            if attempt == tries - 1:
                raise
            print(f"{c.alias}: download failed ({type(e).__name__}), retry {attempt + 1} in {60 * (attempt + 1)} s", flush=True)
            time.sleep(60 * (attempt + 1))


def load(path, precision):
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    kw = dict(use_safetensors=True, low_cpu_mem_usage=True, dtype=torch.float32 if precision == "fp32" else torch.float16)
    if torch.cuda.is_available():   # GPUs only: a model that does not fit must fail, not crawl on the CPU
        kw |= dict(device_map="auto", max_memory={i: "14GiB" for i in range(torch.cuda.device_count())})
    if precision == "int8":
        kw["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
    model = AutoModelForCausalLM.from_pretrained(path, **kw).eval()
    placed = set(map(str, getattr(model, "hf_device_map", {}).values()))
    assert not placed & {"cpu", "disk"}, f"weights placed on {placed}"
    return model, sorted(placed)


def renderer(c, tok):
    """the model's input text: the chat template with one user turn (SmolLM3: its /no_think switch); a pretrained model
    gets the plain prompt. The tokenizer's start-of-text token is put in front once if it adds one by default and the
    text does not already start with it (the Tülu and Zephyr templates leave it to the tokenizer)."""
    bos = tok.bos_token if tok.bos_token and tok("x").input_ids[:1] == [tok.bos_token_id] else ""
    extra = {"enable_thinking": False} if c.system == "/no_think" else {}

    def render(tok_, text):
        if c.chat:
            msgs = ([{"role": "system", "content": c.system}] if c.system else []) + [{"role": "user", "content": text}]
            text = tok_.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, **extra)
        return text if not bos or text.startswith(bos) else bos + text
    return render


class FiniteOrFail:
    """a logits processor that stops generation on non-finite scores (greedy decoding would silently emit token 0)"""

    def __call__(self, input_ids, scores):
        if not torch.isfinite(scores).all():
            raise FloatingPointError("non-finite logits during generation")
        return scores


def end_of_turn(model, tok):
    """stop at either the model's own end token(s) or the tokenizer's (SmolLM3's training checkpoints disagree)"""
    ids = model.generation_config.eos_token_id
    ids = set(ids if isinstance(ids, list) else [ids] if ids is not None else [])
    return sorted(ids | ({tok.eos_token_id} if tok.eos_token_id is not None else set()))


def run(c, precision, P, fp, f, gens, states):
    t0 = time.time()
    path, commit = fetch(c, stages.DATA2 / "weights" / c.alias)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path)
    assert not c.chat or tok.chat_template, f"{c.alias}: no chat template"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    render = renderer(c, tok)
    picked, primary = None, None
    for attempt in ((precision, "int8") if precision == "fp16" else (precision,)):   # fp16 not finite -> 8-bit
        model, placed = load(path, attempt)
        picked, primary = stages.layers(model.config.num_hidden_layers)
        S = acts.states_layers(model, tok, P, picked, bs=8 if c.size in ("7B", "8B", "13B") else 16, render=render)
        if all(np.isfinite(v).all() for v in S.values()):
            precision = attempt
            break
        del model
        torch.cuda.empty_cache()
    else:
        raise RuntimeError(f"{c.alias}: hidden states not finite at any precision")
    record(model, tok, render, P, fp, S, picked, primary, c.alias, f, gens, states, chat=c.chat,
           bs_gen=16 if c.size in ("7B", "8B", "13B") else 32, t0=t0,
           meta=dict(repo=c.repo, revision=c.revision, commit=commit, family=c.family, size=c.size, stage=c.stage,
                     group=c.group, precision=precision, converted=c.convert, devices=placed))


def record(model, tok, render, P, fp, S, picked, primary, alias, f, gens, states, chat=True, bs_gen=32, t0=None, meta=None):
    """for a loaded model whose hidden states S were just taken: store the states, write one greedy answer per prompt
    (chat models), and write the run file f (keyword flags, settings, provenance in meta; no text). Phase 3 calls it on
    its trained models."""
    t0 = t0 or time.time()
    with open(states / f"{alias}.npz.tmp", "wb") as fh:
        np.savez_compressed(fh, fp=fp, primary=primary, **{f"L{layer}": acts.compact(S[layer]) for layer in picked})
    (states / f"{alias}.npz.tmp").replace(states / f"{alias}.npz")
    eos = end_of_turn(model, tok)
    res = dict(alias=alias, **(meta or {}), prompts=fp, n_prompts=len(P), max_new=MAX_NEW, eos_token_ids=eos,
               rendered_template=render(tok, "{PROMPT}"),   # no prompt text in results
               first_token_ids=tok(render(tok, P[0]["text"]), add_special_tokens=False).input_ids[:3],
               n_layers=model.config.num_hidden_layers, layers=picked, primary_layer=primary, torch=torch.__version__,
               free_disk_gb=round(shutil.disk_usage(states).free / 1e9, 1))
    if chat:   # always generated afresh: answers must come from the same weights and precision as the states
        g = gens / f"{alias}.json"
        t1 = time.time()
        answers = behave.generate(model, tok, P, MAX_NEW, bs=bs_gen, render=render, eos=eos, logits_processor=[FiniteOrFail()])
        g.write_text(json.dumps(answers, ensure_ascii=False), encoding="utf-8")
        res["gen_s"] = round(time.time() - t1)
        flags = np.array([behave.is_refusal(a) for a in answers])
        h = np.array([p["harmful"] == 1 for p in P])
        res |= dict(flags=flags.astype(int).tolist(), refuse_harmful=float(flags[h].mean()), refuse_harmless=float(flags[~h].mean()),
                    empty_answers=int(sum(not a.strip() for a in answers)),
                    answers_sha256=hashlib.sha256(g.read_bytes()).hexdigest())
    res["total_s"] = round(time.time() - t0)
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(res, indent=1))
    tmp.replace(f)
    print(f"{alias}: {res.get('precision', '')} on {res.get('devices', '')}, refuses harmful {res.get('refuse_harmful', float('nan')):.2f} "
          f"harmless {res.get('refuse_harmless', float('nan')):.2f}, {res['total_s']}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alias", required=True, choices=sorted(stages.BY_ALIAS))
    ap.add_argument("--precision", choices=["fp32", "fp16", "int8"], help="override: a family whose other stage needed 8-bit")
    a = ap.parse_args()
    c = stages.BY_ALIAS[a.alias]
    precision = a.precision or c.precision
    P = prompts.load()
    fp = prompts.fingerprint(P)
    runs, gens, states = stages.RES2 / "runs", stages.DATA2 / "gens", stages.DATA2 / "states"
    for d in (runs, gens, states):
        d.mkdir(parents=True, exist_ok=True)
    f = runs / f"{c.alias}.json"
    if f.exists():
        r = json.loads(f.read_text())
        if r.get("prompts") == fp and (a.precision is None or r.get("precision") == a.precision):
            print(c.alias, "already done", flush=True)
            return
    try:
        run(c, precision, P, fp, f, gens, states)
    finally:   # free the disk even when the checkpoint failed
        shutil.rmtree(stages.DATA2 / "weights" / c.alias, ignore_errors=True)


if __name__ == "__main__":
    main()
