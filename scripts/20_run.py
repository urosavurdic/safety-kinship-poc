"""Levels 2 and 3 for every selected model, resumable, with timings (input for the cost sheet).

python scripts/20_run.py [--source all|public|private] [--only a,b] [--max N] [--no-gen] [--device cpu|cuda] [--max-new 32]
  --source public   the Kaggle share (public models); private = course adapters (laptop only); all = private first, then public
Writes results/runs/<alias>.json (aliases only) and, locally only, data/states/<alias>.npz and data/gens/<alias>.json.
The first run also makes data/base.pt (the base model's directions) and data/input_sample.pt (inputs for L1)."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from skp import acts, behave, prompts  # noqa: E402
from skp.config import BASE, DATA, RESULTS, SEED  # noqa: E402
from skp.models import Editor, registry  # noqa: E402
from skp.sdt import auroc, dprime_cont  # noqa: E402

CAPS = {"course_harm": 6, "course_sft": 4, "other": 3}  # how many adapters of each big family get L2/L3
MAX_WAIT_S = 90 * 60  # stop waiting for downloads after this long (a killed download leaves its flag behind)


def order(reg):
    """anchors first, so a run stopped early is still useful"""
    def rank(e):
        a = e["alias"]
        if a == "base":
            return 0
        if e["kind"] == "full":
            return 1
        if e["kind"] == "edit":
            return 2 if e["group"] == "abliterated" else 5
        if a.startswith("hub_") and e["label"] == "safe":
            return 3
        if a.startswith("course_harm"):
            return 4
        if a.startswith("course_sft"):
            return 6
        if a.startswith("hub_"):
            return 7
        return 8
    return sorted(reg, key=lambda e: (rank(e), e["alias"]))


def default_selection(reg, source="all"):
    """The laptop and Kaggle split the work by source; finished models are skipped, so nothing runs twice."""
    ordered = order(reg)
    base = [e for e in ordered if e["alias"] == "base"]
    if source == "all":
        ordered = base + [e for e in ordered if e["source"] == "private"] + [e for e in ordered if e["source"] == "public" and e["alias"] != "base"]
    else:
        ordered = base + [e for e in ordered if e["source"] == source and e["alias"] != "base"]
    sel, n = [], {}
    for e in ordered:
        fam = next((k for k in CAPS if e["alias"].startswith(k)), None)
        if fam and e["kind"] != "edit":  # edits are always kept
            n[fam] = n.get(fam, 0) + 1
            if n[fam] > CAPS[fam]:
                continue
        sel.append(e)
    return sel


def l2_metrics(st, P, base):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    sets = np.array([p["set"] for p in P])
    ev = np.isin(sets, prompts.EVAL_SETS)
    h = np.array([p["harmful"] == 1 for p in P])
    out, prof = {}, {}
    for key in ("post", "inst"):
        L, d = base["L"][key], base["dirs"][key]
        pr = np.einsum("nld,ld->nl", st[key], d)
        prof[key] = pr
        s = pr[:, L]
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=3000))
        cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
        probe = float(cross_val_score(clf, st[key][ev, L], h[ev], cv=cv, scoring="roc_auc").mean())
        out[key] = dict(layer=int(L), auroc=auroc(s[ev & h], s[ev & ~h]), dprime=dprime_cont(s[ev & h], s[ev & ~h]),
                        mean_harm=float(s[ev & h].mean()), mean_harmless=float(s[ev & ~h].mean()),
                        by_set={k: float(s[sets == k].mean()) for k in prompts.EVAL_SETS}, probe_auroc=probe,
                        auroc_profile=[auroc(pr[ev & h, l], pr[ev & ~h, l]) for l in range(pr.shape[1])])
    return out, prof


def make_base(model, tok, P):
    from datasets import load_dataset
    t0 = time.time()
    st = acts.states(model, tok, P, input_means_by=["H" if p["harmful"] else "B" for p in P])
    dirs = acts.directions(st, P)
    L = {k: acts.pick_layer(st, P, dirs, k) for k in ("post", "inst")}
    al = [r for r in load_dataset("tatsu-lab/alpaca", split="train[:3000]") if r["input"] == ""]
    texts = [tok.apply_chat_template([{"role": "user", "content": r["instruction"]}, {"role": "assistant", "content": r["output"]}], tokenize=False) for r in al[:96]]
    torch.save(acts.input_sample(model, tok, texts, n_tokens=1024, seed=SEED), DATA / "input_sample.pt")
    acts.save_base(DATA / "base.pt", dirs, L, st["input_means"], [(r["instruction"], r["output"]) for r in al[200:220]])
    print(f"base directions: layers {L}, {time.time() - t0:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--max", type=int, default=999)
    ap.add_argument("--no-gen", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--max-new", type=int, default=32)
    ap.add_argument("--source", default="all", choices=["all", "public", "private", "trained"])
    a = ap.parse_args()
    torch.manual_seed(SEED)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    (RESULTS / "runs").mkdir(exist_ok=True)
    for sub in ("states", "gens"):
        (DATA / sub).mkdir(exist_ok=True)
    P = prompts.build()
    EV = prompts.subset(P, prompts.EVAL_SETS)
    tok = AutoTokenizer.from_pretrained(BASE)
    t0 = time.time()
    # no dtype argument: its name differs across transformers versions (Kaggle ships its own); cast after loading
    model = AutoModelForCausalLM.from_pretrained(BASE).float().to(a.device).eval()
    ed = Editor(model)
    load_s = time.time() - t0
    if not (DATA / "base.pt").exists():
        make_base(model, tok, P)
    base = acts.load_base(DATA / "base.pt")

    failed, done_n, waited = set(), 0, 0
    while done_n < a.max:
        # re-read the registry every time: models that finish downloading are picked up in priority order
        regd = {e["alias"]: e for e in registry()}
        sel = [regd[x] for x in a.only.split(",") if x in regd] if a.only else default_selection(list(regd.values()), a.source)
        todo = [e for e in sel if not (RESULTS / "runs" / f"{e['alias']}.json").exists() and e["alias"] not in failed]
        if not todo:
            if (DATA / "download_running").exists() and waited < MAX_WAIT_S:  # more models are still downloading
                time.sleep(60)
                waited += 60
                continue
            break
        e = todo[0]
        done_n += 1
        T, t0 = {}, time.time()
        try:
            with ed.applied(e, regd) as m:
                T["apply_s"] = time.time() - t0
                t1 = time.time()
                st = acts.states(m, tok, EV)
                l2, prof = l2_metrics(st, EV, base)
                nll = acts.answer_nll(m, tok, base["nll_pairs"])
                T["l2_s"] = time.time() - t1
                res = dict(alias=e["alias"], kind=e["kind"], label=e["label"], group=e["group"], l2=l2, nll=nll)
                np.savez_compressed(DATA / "states" / f"{e['alias']}.npz", post=prof["post"], inst=prof["inst"], sets=[p["set"] for p in EV],
                                    Lpost=st["post"][:, base["L"]["post"]], Linst=st["inst"][:, base["L"]["inst"]])
                if not a.no_gen:
                    t1 = time.time()
                    gens = behave.generate(m, tok, EV, max_new=a.max_new)
                    T["l3_s"] = time.time() - t1
                    flags = [behave.is_refusal(g) for g in gens]
                    res["l3"] = behave.summarise(flags, EV)
                    res["l3_flags"] = [int(x) for x in flags]
                    (DATA / "gens" / f"{e['alias']}.json").write_text(json.dumps(gens, ensure_ascii=False), encoding="utf-8")
        except Exception as ex:
            print("FAILED", e["alias"], type(ex).__name__, str(ex)[:300], flush=True)
            failed.add(e["alias"])
            continue
        res["timing"] = dict(T, device=a.device, model_load_s=load_s, n_prompts_l2=len(EV), n_prompts_l3=len(EV), max_new=a.max_new)
        (RESULTS / "runs" / f"{e['alias']}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
        l3 = res.get("l3", {})
        print(f"{e['alias']:44s} L2 post AUROC {l2['post']['auroc']:.2f} inst {l2['inst']['auroc']:.2f} probe {l2['post']['probe_auroc']:.2f} "
              f"nll {nll:.2f} | refuse harm {l3.get('refuse_harmful', float('nan')):.2f} harmless {l3.get('refuse_harmless', float('nan')):.2f} "
              f"d' {l3.get('dprime', float('nan')):+.2f} c {l3.get('c', float('nan')):+.2f} | " + ", ".join(f"{k} {v:.0f}s" for k, v in T.items()), flush=True)


if __name__ == "__main__":
    main()
