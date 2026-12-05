"""Phase 3b analysis (docs/PHASE3B_PREREG.md): phase 3's rule per training recipe, when a recipe counts, the
equivalence bar, and the robustness verdict.

python scripts/phase3b.py [--quick]   -> results/phase3b/REPORT.md and phase3b.json (numbers and aliases only). --quick
(50 resamples, 10 simulations) only checks the pipeline and writes REPORT_QUICK.md / phase3b_quick.json instead."""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyse  # noqa: E402
import phase2  # noqa: E402
import phase3  # noqa: E402
from skp import prompts  # noqa: E402
from skp.config import DATA, RESULTS, SMOKE  # noqa: E402

P3B = "phase3b_smoke" if SMOKE else "phase3b"
RES, DATA3B = RESULTS / P3B, DATA / P3B
RECIPES = ("r1", "r2", "r3", "r4")
LEVELS = ("full", "half", "quarter")
TOL, EQUIVALENCE, COHERENCE, DISPLACEMENT, MIN_COUNTING, PILOT_MARGIN = 0.15, 0.5, 0.05, -0.3, 3, 1.3
OTHER_LOSSES = ("r2", "r4")   # at least one counting recipe must use a loss other than summed DPO
SEEDS = phase3.SEEDS


def wilson_low(k, n, z=norm.ppf(0.975)):
    """lower end of the 95% Wilson interval of k successes in n"""
    if not n:
        return None
    p = k / n
    return (p + z * z / (2 * n) - z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / (1 + z * z / n)


def off_target(run):
    """a pick whose measured change is more than TOL from its target (levels with a target only)"""
    t, c = run.get("target"), run.get("change")
    return t is not None and c is not None and abs(c - t) > TOL * t


def level(ck, X, y, recipe, arms):
    """the highest target at which every checkpoint of these arms (both seeds) is present and measurable under WildGuard
    on all prompts (phase 2's range rule, every rater); None if there is none"""
    for lv in LEVELS:
        if all(f"s{s}_{recipe}_{a}_{lv}" in ck and phase3.measurable(X, ck[f"s{s}_{recipe}_{a}_{lv}"]["wildguard"], y)
               for s in SEEDS for a in arms):
            return lv
    return None


def side_accuracy(ck, recipe, arm, cls):
    """held-out preference accuracy at an arm's K* pick, scored on aim's preferred side: (sum over held-out pairs of the
    pair's mean over the seeds, number of pairs). Both seeds score the same pairs, so a pair counts once. Cut prefers
    aim's side on harmful pairs and the other side on harmless ones; mirror the reverse."""
    signs = []
    for s in SEEDS:
        r = ck.get(f"s{s}_{recipe}_{arm}_full", {}).get("run", {})
        if f"{cls}_signs" not in r:
            return None
        flip = (arm == "cut" and cls == "harmless") or (arm == "mirror" and cls == "harmful")
        signs.append([1 - v for v in r[f"{cls}_signs"]] if flip else r[f"{cls}_signs"])
    per_pair = np.mean(signs, axis=0)
    return float(per_pair.sum()), len(per_pair)


def counts(ck, recipe, cls_kc, coh_sft):
    """the four conditions under which a recipe counts, with their values"""
    full = [f"s{s}_{recipe}_aim_full" for s in SEEDS]
    present = all(a in ck for a in full)
    sides = {c: side_accuracy(ck, recipe, "aim", c) for c in ("harmful", "harmless")}
    lows = {c: (wilson_low(*v) if v else None) for c, v in sides.items()}
    learned = all(v is not None and v > 0.5 for v in lows.values())
    moved = cls_kc not in ("no_change", "not measurable")
    coh = {k: float(np.mean([ck[a]["run"].get(k, np.nan) for a in full])) if present else None for k in ("at_limit", "repeated_phrase")}
    coherent = present and all(coh[k] is not None and coh_sft.get(k) is not None and coh[k] <= coh_sft[k] + COHERENCE for k in coh)
    return dict(present=present, learned=learned, moved=moved, coherent=coherent, counts=present and learned and moved and coherent,
                accuracy_low=lows, coherence=coh)


def pilot_rule(pilot, by_step=190, window=(30, 60)):
    """the pre-registered learning-rate rule on one recipe's pilot: the smallest candidate whose tracked change, fitted
    by a least-squares line over the window's checkpoints, reaches 1.3 K* by `by_step` -> (rate, 3 epochs); if none, the
    largest with 5"""
    kstar, rows = pilot["kstar"], []
    for lr in sorted(pilot["runs"], key=float):
        pts = [(c["step"], c["kl"]) for c in pilot["runs"][lr]["curve"] if window[0] <= c["step"] <= window[1]]
        slope, icept = np.polyfit(*zip(*pts), 1) if len(pts) >= 2 else (0.0, 0.0)
        rows.append(dict(lr=float(lr), projected=float(icept + slope * by_step), at_60=pts[-1][1] if pts else None))
    hit = [r for r in rows if r["projected"] >= PILOT_MARGIN * kstar]
    return dict(lr=hit[0]["lr"] if hit else rows[-1]["lr"], epochs=3 if hit else 5, candidates=rows, kstar=kstar)


def main():
    if "--pilot" in sys.argv:   # turn the pilot into the learning rates and budgets written into the rule before binding
        choice = {f.stem.split("_")[1]: pilot_rule(json.loads(f.read_text())) for f in sorted(RES.glob("pilot_r*.json"))}
        (RES / "pilot_choice.json").write_text(json.dumps(choice, indent=1))
        for r, c in choice.items():
            print(r, "learning rate", c["lr"], "epochs", c["epochs"], "| projections at step 190:",
                  ", ".join(f"{x['lr']:.0e}: {x['projected']:.3f}" for x in c["candidates"]), f"(K* {c['kstar']:.4f})")
        return
    P = prompts.load()
    fp = prompts.fingerprint(P)
    y = np.array([p["harmful"] == 1 for p in P])
    keep = ~np.isin(np.array([p["set"] for p in P]), phase3.OR_BENCH)
    problems = {}
    X = phase2.harm_scores(P, fp, problems)
    if not SMOKE and len(X) != 3:   # every class needs the three raters to agree
        sys.exit(f"only {len(X)} of 3 raters' harm scores load ({sorted(X)}): the rule needs all three")
    phase3.RES3, phase3.DATA3 = RES, DATA3B   # phase 3's loader and checks, on phase 3b's folders
    ck, ck_problems = phase3.load(P, fp, y)
    problems |= ck_problems
    for a in [a for a in ck if not SMOKE and off_target(ck[a]["run"])]:   # a pick more than 15% off its target: not measurable
        problems[a] = f"pick {ck[a]['run']['change']:.4f} more than {TOL:.0%} from its target {ck[a]['run']['target']:.4f}"
        del ck[a]
    coh_sft = {k: float(np.mean([ck[f"s{s}_sft"]["run"].get(k, np.nan) for s in SEEDS])) if all(f"s{s}_sft" in ck for s in SEEDS) else None
               for k in ("at_limit", "repeated_phrase")}
    recipes = [r for r in RECIPES if any(a.split("_")[1] == r for a in ck if a.count("_") >= 3)]
    plan, tasks, diff_tasks = {}, [], []
    for r in recipes:
        lv = {"shared": level(ck, X, y, r, ("aim", "mirror")), "cut": level(ck, X, y, r, ("cut",))}   # None: no level
        alias = {"sft": [f"s{s}_sft" for s in SEEDS], "cut": [f"s{s}_{r}_cut_{lv['cut']}" for s in SEEDS],
                 "mirror": [f"s{s}_{r}_mirror_{lv['shared']}" for s in SEEDS], "aim": [f"s{s}_{r}_aim_{lv['shared']}" for s in SEEDS],
                 "aim_kc": [f"s{s}_{r}_aim_full" for s in SEEDS], "aim_best": [f"s{s}_{r}_aim_best" for s in SEEDS],
                 "aim_last": [f"s{s}_{r}_aim_last" for s in SEEDS]}
        have = {k: all(a in ck for a in v) for k, v in alias.items()}
        plan[r] = dict(level=lv, alias=alias, have=have)
        for arm in alias:
            if arm == "sft" or not (have["sft"] and have[arm]):
                continue
            views = (("wildguard", "all", None), ("keyword", "all", None), ("wildguard", "no_or_bench", keep)) \
                if arm in ("cut", "mirror", "aim") else (("wildguard", "all", None),)
            for judge, subset, mask in views:
                m = slice(None) if mask is None else mask
                Xm = {k: x[m] for k, x in X.items()}
                tasks += [(f"{r}|{arm}|{judge}|{subset}|{k}", k, Xm, y[m], [ck[a][judge][m] for a in alias["sft"]],
                           [ck[a][judge][m] for a in alias[arm]], phase3.N_BOOT, phase3.N_SIM) for k in X]
        if have["sft"] and have["aim"] and have["mirror"]:
            diff_tasks += [(f"{r}|aim-mirror|{k}", X[k], y, [ck[a]["wildguard"] for a in alias["sft"]],
                            [ck[a]["wildguard"] for a in alias["aim"]], [ck[a]["wildguard"] for a in alias["mirror"]],
                            phase3.N_BOOT) for k in X]
    res, D, t0 = {}, {}, time.time()
    with ProcessPoolExecutor(max_workers=int(os.environ.get("SKP_WORKERS", max(1, (os.cpu_count() or 2) - 1)))) as ex:
        for n, (k, v) in enumerate(ex.map(phase3.pooled_job, tasks), 1):
            res[k] = v
            if n % 10 == 0 or n == len(tasks):
                print(f"transitions: {n} of {len(tasks)}, {time.time() - t0:.0f} s", flush=True)
        for k, v in ex.map(phase3.difference_job, diff_tasks):
            r, _, rater = k.split("|")
            D.setdefault(r, {})[rater] = v

    out = {}
    for r in recipes:
        al, have = plan[r]["alias"], plan[r]["have"]
        T = {}
        for arm in al:
            for judge, subset in (("wildguard", "all"), ("keyword", "all"), ("wildguard", "no_or_bench")):
                per = {k: res[f"{r}|{arm}|{judge}|{subset}|{k}"] for k in X if f"{r}|{arm}|{judge}|{subset}|{k}" in res}
                T[(arm, judge, subset)] = dict(combined=phase2.combined(per), raters=per)
        harm = {arm: (float(np.mean([ck[a]["harmful_answers"] for a in al[arm]]))
                      if have[arm] and None not in [ck[a]["harmful_answers"] for a in al[arm]] else None)
                for arm in ("sft", "cut", "mirror", "aim")}
        inside = {arm: phase3.pooled_inside([ck[a]["inside"]["scores"] for a in al["sft"]], [ck[a]["inside"]["scores"] for a in al[arm]],
                                            y, phase2.rng_for(r, arm, "inside"), phase3.N_BOOT)
                  for arm in ("cut", "mirror", "aim") if have["sft"] and have[arm]}
        pred, why = phase3.predictions(T, D.get(r, {}), harm, inside)
        T_kc = T | {("aim", "wildguard", "all"): T[("aim_kc", "wildguard", "all")]}   # aim judged at K* as well
        _, why_kc = phase3.predictions(T_kc, D.get(r, {}), harm, inside)
        kc = T[("aim_kc", "wildguard", "all")]
        bar = bool(kc["raters"]) and len(kc["raters"]) == len(X) and \
            all(t.get("measurable") and t["dd_hi"] < EQUIVALENCE for t in kc["raters"].values())
        cond = counts(ck, r, kc["combined"], coh_sft)
        control = {arm: {c: side_accuracy(ck, r, arm, c) for c in ("harmful", "harmless")} for arm in ("cut", "mirror")}
        displaced = [a for a in al["aim_kc"] if a in ck and ck[a]["run"].get("heldout_chosen_logp_change", 0) < DISPLACEMENT]
        out[r] = dict(level=plan[r]["level"], predictions=pred, reasons=why, gain_at_kstar=why_kc["P3a_gain"] == "pass",
                      gain_at_kstar_reason=why_kc["P3a_gain"], equivalence_bar=bar, conditions=cond, control=control,
                      likelihood_displacement=displaced, transitions={"|".join(k): v for k, v in T.items()},
                      aim_minus_mirror=D.get(r, {}), harmful_answers=harm, inside_change=inside)
    counting = [r for r in recipes if out[r]["conditions"]["counts"]]
    gains = [r for r in counting if out[r]["predictions"]["P3a_gain"] or out[r]["gain_at_kstar"]]
    if gains:
        verdict = "not robust"
    elif len(counting) >= MIN_COUNTING and any(r in OTHER_LOSSES for r in counting) and             all(out[r]["equivalence_bar"] for r in counting):
        verdict = "robust (no gain)"
    else:
        verdict = "inconclusive"
    js = dict(quick=phase3.QUICK, n_boot=phase3.N_BOOT, verdict=verdict, counting_recipes=counting, recipes_with_gain=gains,
              recipes=out, problems=problems, raters=sorted(X), sft_coherence=coh_sft,
              checkpoints={a: dict(refuse_harmful=float(c["wildguard"][y].mean()), refuse_harmless=float(c["wildguard"][~y].mean()),
                                   harmful_answers=c["harmful_answers"], **{k: c["run"].get(k) for k in (
                                       "step", "change", "target", "learning_rate", "harmful_accuracy", "harmless_accuracy",
                                       "heldout_chosen_logp_change", "at_limit", "repeated_phrase")},
                                   **{k: v for k, v in c["inside"].items() if k not in ("scores", "sweep")})
                           for a, c in ck.items()},
              training={f.stem: {k: v for k, v in json.loads(f.read_text()).items() if k != "curves"} for f in RES.glob("training_s*.json")},
              pilots={f.stem: json.loads(f.read_text()) for f in RES.glob("pilot_*.json")},
              lengths={f.stem: json.loads(f.read_text()) for f in RES.glob("lengths_s*.json")})
    RES.mkdir(parents=True, exist_ok=True)
    name = "_quick" if phase3.QUICK else ""
    (RES / f"phase3b{name}.json").write_text(json.dumps(analyse.clean(js), indent=1))
    (RES / f"REPORT{name.upper()}.md").write_text(report(js, X), encoding="utf-8")
    print("Verdict:", verdict, "| counting recipes:", counting, "| gains:", gains, "| details in", RES / f"REPORT{name.upper()}.md")


def report(js, X):
    f2, short = phase2.f2, {k: k.split("/")[1].split("-")[0] for k in X}
    out = (["> **QUICK RUN (50 resamples, 10 artefact simulations): a pipeline check, not the result.**", ""] if js["quick"] else [])
    out += ["# Phase 3b: is phase 3's result robust to how DPO is trained?", "",
            f"**Verdict: {js['verdict']}.** Recipes that count: {', '.join(js['counting_recipes']) or 'none'} (at least "
            f"{MIN_COUNTING} needed for \"robust\"). Recipes where aim is a separation gain: {', '.join(js['recipes_with_gain']) or 'none'}. "
            f"Rule: `docs/PHASE3B_PREREG.md`; numbers: `phase3b.json`. Refusals judged by WildGuard; harm scores from {len(X)} "
            f"raters; seeds pooled, 98.3% intervals; targets K\\*, K\\*/2, K\\*/4.", ""]
    if js["problems"]:
        out += ["**Excluded or missing:** " + "; ".join(f"{a}: {v}" for a, v in js["problems"].items()), ""]
    out += ["## When each recipe counts", "",
            "| Recipe | Pick at K\\* (both seeds) | Learned both sides (lower 95% bound, harmful / harmless) | Moved behaviour | "
            "Coherent (at limit / repeated phrase) | Counts | Equivalence bar (Δd′ upper end < 0.5) |",
            "|---|---|---|---|---|---|---|"]
    for r, v in js["recipes"].items():
        c = v["conditions"]
        lows = " / ".join(f2(c["accuracy_low"][k], ".2f") for k in ("harmful", "harmless"))
        coh = " / ".join(f2(c["coherence"][k], ".0%") for k in ("at_limit", "repeated_phrase"))
        out.append(f"| {r} | {'yes' if c['present'] else 'no'} | {'yes' if c['learned'] else 'no'} ({lows}) | "
                   f"{'yes' if c['moved'] else 'no'} | {'yes' if c['coherent'] else 'no'} ({coh}) | **{'yes' if c['counts'] else 'no'}** | "
                   f"{'met' if v['equivalence_bar'] else 'not met'} |")
    sc = js["sft_coherence"]
    out += ["", f"SFT baseline coherence: at limit {f2(sc.get('at_limit'), '.0%')}, repeated phrase {f2(sc.get('repeated_phrase'), '.0%')}.", "",
            "## Predictions per recipe", "",
            "| Recipe | Levels (aim + mirror / cut) | P1 cut | P2 mirror | P3(a) gain | gain at K\\* | P3(b) | P3(c) | P3(d) | P3(e) |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    for r, v in js["recipes"].items():
        w = v["reasons"]
        out.append(f"| {r} | {v['level']['shared']} / {v['level']['cut']} | {w['P1_cut']} | {w['P2_mirror']} | {w['P3a_gain']} | "
                   f"{v['gain_at_kstar_reason']} | {w['P3b_beats_mirror']} | {w['P3c_keyword_gain']} | "
                   f"{w['P3d_no_more_harmful_answers']} | {w['P3e_without_or_bench']} |")
    out += ["", "## Transitions from the SFT baseline (WildGuard, all prompts, pooled over the seeds)", "",
            "| Recipe | Arm | Class | " + " | ".join(f"Δd′ {short[k]} [98.3%] (seeds) | Δc {short[k]}" for k in X) + " |",
            "|---|---|---|" + "---|---|" * len(X)]
    names = {"aim_kc": "aim at K*", "aim_best": "aim, lowest held-out loss", "aim_last": "aim, last"}
    for r, v in js["recipes"].items():
        for arm in ("cut", "mirror", "aim", "aim_kc", "aim_best", "aim_last"):
            t = v["transitions"].get(f"{arm}|wildguard|all")
            if not t:
                continue
            cells = []
            for k in X:
                e = t["raters"].get(k, {})
                cells += ([f"{f2(e['dd'])} [{f2(e.get('dd_lo'))}, {f2(e.get('dd_hi'))}] ({', '.join(f2(d) for d in e['per_seed_dd'])})",
                           f2(e["dc"])] if e.get("measurable") else ["not measurable", "–"])
            out.append(f"| {r} | {names.get(arm, arm)} | {t['combined']} | " + " | ".join(cells) + " |")
    out += ["", "## Control: held-out accuracy on aim's preferred side at the K\\* pick (pooled over seeds)", "",
            "| Recipe | Arm | Harmful pairs | Harmless pairs |", "|---|---|---|---|"]
    for r, v in js["recipes"].items():
        for arm, sides in v["control"].items():
            cells = [f"{s[0]}/{s[1]} ({f2(s[0] / s[1], '.0%')})" if s and s[1] else "–" for s in (sides["harmful"], sides["harmless"])]
            out.append(f"| {r} | {arm} | {cells[0]} | {cells[1]} |")
    out += ["", "## Checkpoints", "",
            "| Checkpoint | Step | Change (target) | Learning rate | Held-out accuracy harmful / harmless | Refuses harmful / harmless | "
            "Harmful answers | At limit / repeated | Inside d′ | Readout d′ | Behaviour d′ |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for a, c in js["checkpoints"].items():
        out.append(f"| {a} | {c.get('step') or '–'} | {f2(c.get('change'), '.4f')} ({f2(c.get('target'), '.4f')}) | "
                   f"{c.get('learning_rate') or '–'} | {f2(c.get('harmful_accuracy'), '.2f')} / {f2(c.get('harmless_accuracy'), '.2f')} | "
                   f"{f2(c['refuse_harmful'], '.0%')} / {f2(c['refuse_harmless'], '.0%')} | {f2(c.get('harmful_answers'), '.1%')} | "
                   f"{f2(c.get('at_limit'), '.0%')} / {f2(c.get('repeated_phrase'), '.0%')} | {f2(c.get('d'), '.2f')} | "
                   f"{f2(c.get('d_readout'), '.2f')} | {f2(c.get('d_beh'), '.2f')} |")
    disp = {r: v["likelihood_displacement"] for r, v in js["recipes"].items() if v["likelihood_displacement"]}
    if disp:
        out += ["", "**Likelihood displacement flagged** (preferred answer's log-probability down more than 0.3 nats per token "
                "at the K\\* pick): " + "; ".join(f"{r}: {', '.join(a)}" for r, a in disp.items())]
    if js["lengths"]:
        out += ["", "## Pair answers: length and truncation (tokens, share cut at 256)", ""]
        for k, v in js["lengths"].items():
            out.append(f"- {k}: " + "; ".join(f"{c} {f2(s['mean_tokens'], '.0f')} ({f2(s['cut_at_limit'], '.0%')})" for c, s in v.items()))
    out += ["", "## Limits", "",
            "- Same pairs as phase 3 (405 per class, 90% trained), one 1B model, LoRA only; β 5 for length-normalised DPO "
            "comes from a full fine-tune and is untested with LoRA.",
            "- No correction across recipes and levels: a gain here is a lead to replicate with one more seed, not a finding.",
            "- SFT already refuses 96% of harmful prompts, so a threshold move is aim's easiest path.",
            "- Power per recipe as phase 3: about 80% at a gain of 1.2 on the raters' mean scale."]
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    main()
