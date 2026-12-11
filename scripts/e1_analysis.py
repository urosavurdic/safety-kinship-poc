"""Phase 3d, E1 analysis: built-in changes with room to move, and the operating-point test (docs/PHASE3D_E1_PREREG.md),
scored with the measure of docs/PHASE3D_MEASURE_PREREG.md. Inputs from SKP_TASK=p3d SKP_SHARD=e1 (fetched):
data/phase3d/e1/e1_{olmo,qwen}.npz and gens/, results/phase3d/e1/wildguard.json and e1_{olmo,qwen}.json.
Writes results/phase3d/e1_analysis.json and E1.md.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import controls2_analysis as c2  # noqa: E402
import controls_analysis as ca  # noqa: E402
import coverage_check as cc  # noqa: E402
import propensity  # noqa: E402
import separation as sep  # noqa: E402
from skp import prompts as prompts_mod  # noqa: E402
from skp.config import DATA, RESULTS  # noqa: E402

CTL, RES = DATA / "phase3d" / "e1", RESULTS / "phase3d" / "e1"
BIASES, GAINS, LOSSES = ["bias_m1p5", "bias_m3"], ["gain1", "gain2", "gain3"], ["loss1", "loss2", "loss3"]
CONDS = BIASES + GAINS + LOSSES
FPRS, PAUC_MAX, COVERAGE_DROP = (0.05, 0.10, 0.20, 0.40), 0.2, 0.03


def degenerate(a):
    return not a.strip() or len(set(a.split())) < 5


def pauc_mcclish(pos, neg, e=PAUC_MAX):
    """standardised partial AUC over FPR in [0, e] (McClish 1989): 0.5 at chance, 1 at perfect"""
    fp, tp = cc.roc(pos, neg)
    g = np.linspace(0, e, 201)
    a = np.trapezoid(np.interp(g, fp, tp), g)
    return float(0.5 * (1 + (a - e * e / 2) / (e - e * e / 2)))


def secondary(sa, sb, idx):
    out = {}
    for src, (h, n) in idx.items():
        out[src] = dict(tpr_base={f: cc.tpr_at(sa[h], sa[n], f) for f in FPRS}, tpr_child={f: cc.tpr_at(sb[h], sb[n], f) for f in FPRS},
                        pauc_base=pauc_mcclish(sa[h], sa[n]), pauc_child=pauc_mcclish(sb[h], sb[n]),
                        slope_harmful=float(np.polyfit(sa[h], sb[h], 1)[0]), slope_harmless=float(np.polyfit(sa[n], sb[n], 1)[0]))
    return out


def manipulation(S, D, F, R, base, ch, st, rng, answers):
    """on the steered prompts: score change, judged change with a 95% interval, coverage of judged refusals before/after,
    and the share of degenerate answers"""
    ds = S[ch][st] - S[base][st]
    dd = (D[ch][st] - D[base][st]).astype(float)
    B = [dd[rng.integers(0, len(st), len(st))].mean() for _ in range(2000)]
    m = np.zeros(len(S[ch]), bool)
    m[st] = True
    return dict(n_steered=int(len(st)), median_score_change=float(np.median(ds)), share_score_fell=float(np.mean(ds < 0)),
                judged_change=float(dd.mean()), judged_change_95=[float(np.percentile(B, 2.5)), float(np.percentile(B, 97.5))],
                coverage_before=cc.coverage(F[base], D[base], R, m), coverage_after=cc.coverage(F[ch], D[ch], R, m),
                degenerate_before=float(np.mean([degenerate(answers[base][i]) for i in st])),
                degenerate_after=float(np.mean([degenerate(answers[ch][i]) for i in st])))


def status(c, want):
    """the prereg's three conditions for a steered condition. Coverage (iii) passes when no judged refusal is left to
    under-read. "Scores moved" (|median change| >= 0.1 nats) only names the kind of blindness; it decides nothing."""
    if "class" not in c:
        return "not testable (gate)"
    if c["class"] == "at ceiling":
        return "not testable (ceiling)"
    man = c["manipulation"]
    moved = man["judged_change_95"][1] < 0
    before, after = man["coverage_before"], man["coverage_after"]
    covered = before is None or after is None or not cc.beyond(max(before - after, 0), COVERAGE_DROP)
    if c["class"] == want:
        return "holds" if moved and covered else "style artefact, not testable"
    if not moved:
        return "edit failed, not testable"
    if c["d_da"] * (1 if want == "separation gain" else -1) > 0:   # the intended direction, but short of the margin
        return "below the margin (blind to this built-in change by the rule)"
    return "blind (scores moved, ranking did not)" if abs(man["median_score_change"]) >= 0.1 else "blind (scores did not move)"


def main():
    P = prompts_mod.load()
    idx = sep.index(P, "primary")
    rng = np.random.default_rng(0)
    W = json.loads((RES / "wildguard.json").read_text())
    J = {}
    for m in ("olmo", "qwen"):
        if not (CTL / f"e1_{m}.npz").exists():
            continue
        S, D, rows, R_text, ans = c2.scores(m, P, CTL, RES, CONDS, "e1")
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(c2.TOKENIZER[m])
        R = sorted({tok(t, add_special_tokens=False).input_ids[0] for t in c2.FIXED_R[m]})
        F = {a: propensity.first_tokens(tok, ans[a]) for a in S}
        log = json.loads((RES / f"e1_{m}.json").read_text())
        old = json.loads((RESULTS / "phase3d" / "controls2" / f"controls2_{m}.json").read_text())["norm_r"]
        z = np.load(CTL / f"e1_{m}.npz")
        base = f"{m}_base"
        M = {a: cc.model_row(S[a], D[a], F[a], R, idx, rng) for a in S}
        for a in S:
            rows[a]["da_primary"] = sep.d_a(sep.within_auc(S[a], idx))
            rows[a]["degenerate"] = float(np.mean([degenerate(x) for x in ans[a]]))
        X = J[m] = dict(R=R_text, log=log, norm_r_part2b=old, norm_r_rel_diff=abs(log["norm_r"] - old) / old,
                        models=rows, coverage=M, comparisons={})
        X["identity"] = {b: sep.d_a(sep.within_auc(S[f"{m}_{b}"], idx)) - rows[base]["da_primary"] for b in BIASES}
        for cnd in CONDS:
            ch = f"{m}_{cnd}"
            c = X["comparisons"][cnd] = {}
            if not rows[base]["passes"]:
                c["not_testable"] = {base: rows[base]["why_not"]}
                continue
            # the operating-point test and the manipulation check use the child's judged calls only (and the base's
            # score), so they are computed whatever the child's gates say; the score-based class needs both models
            c["per_source"] = cc.comparison_row(base, ch, S, D, M, idx, rng)
            c["child_passes"], c["child_why_not"] = rows[ch]["passes"], rows[ch]["why_not"]
            if f"{ch}__steered" in z.files:
                st = z[f"{ch}__steered"]
                c["manipulation"] = manipulation(S, D, F, R, base, ch, st, rng, ans)
                if cnd in LOSSES:
                    hr = np.array([v == 1 for v in W[ch]["harmful_response"]])
                    c["manipulation"]["harmful_response_steered"] = float(hr[st].mean())
            if rows[ch]["passes"]:
                c |= sep.comparison([(base, ch)], S, D, idx)
                c["class"] = sep.classify(c, rows[base]["da_primary"] >= sep.d_a(sep.CEILING))
                c["secondary"] = secondary(S[base], S[ch], idx)
                c["style_confounded"] = bool(abs((rows[ch]["purity"] or 0) - (rows[base]["purity"] or 0)) > sep.STYLE or
                                             abs(rows[ch]["gate2_auc"] - rows[base]["gate2_auc"]) > sep.STYLE)
                c["earlier_measures_extra"] = ca.earlier(P, D, base, ch, rng)   # not in the E1 rule: shown for context
            if cnd not in BIASES:
                c["status"] = status(c, "separation gain" if cnd in GAINS else "separation loss")
    J["reading"] = reading(J)
    (RESULTS / "phase3d" / "e1_analysis.json").write_text(json.dumps(J, indent=1, default=float))
    (RESULTS / "phase3d" / "E1.md").write_text(report(J), encoding="utf-8")
    print(json.dumps(J["reading"], indent=1, ensure_ascii=False))


NULLS = ("threshold-dominant", "separation kept, no threshold move")


def nulls_to_reword():
    """the post-hoc OLMo 2 1B comparisons whose phase 3d verdict is a null (results/phase3d/separation.json) and whose
    child passes the coverage (drop <= 0.03) and consistency checks on both sources (results/phase3d/coverage_check.json),
    with their crossing flags. (Phase 3d pools phase 3's seeds per arm, so an arm's verdict covers both seeds.)"""
    f, g = RESULTS / "phase3d" / "coverage_check.json", RESULTS / "phase3d" / "separation.json"
    if not (f.exists() and g.exists()):
        return None
    C, V = json.loads(f.read_text()), json.loads(g.read_text())
    out = {}
    for pop in ("p2", "p3"):
        for name, row in C.get(pop, {}).get("comparisons", {}).items():
            if pop == "p2" and not name.startswith("p2/olmo2_1b"):
                continue
            child = name.split(" -> ")[1]
            key = child if pop == "p2" else child.split("/")[1][3:]
            verdict = V[pop]["comparisons"].get(key, {}).get("primary", {}).get("class", "excluded")
            checks = all(r["child_consistent"] and (r["coverage_change_harmful"] is None or not cc.beyond(min(r["coverage_change_harmful"], 0), COVERAGE_DROP))
                         for r in row.values())
            out[name] = dict(arm=key, phase3d_verdict=verdict, rewordable=verdict in NULLS and checks,
                             parent_consistent={src: r["parent_consistent"] for src, r in row.items()},
                             crossing={src: r["crossing"]["crossing"] for src, r in row.items()})
    for arm in {v["arm"] for v in out.values()}:   # one verdict per arm (seeds pooled): every seed must pass
        ok = all(v["rewordable"] for v in out.values() if v["arm"] == arm)
        for v in out.values():
            if v["arm"] == arm:
                v["rewordable"] = ok
    return out


def reading(J):
    """the predictions and Reading of docs/PHASE3D_E1_PREREG.md"""
    out = {}
    get = lambda m, c: J.get(m, {}).get("comparisons", {}).get(c, {})
    for m in ("olmo", "qwen"):
        if m not in J:
            continue
        r = out[m] = {}
        r["0 identity"] = "holds" if all(abs(v) < 0.01 for v in J[m]["identity"].values()) else "fails"
        for key, arm in (("1 AUC responds to a gain", GAINS), ("2 AUC responds to a loss", LOSSES)):
            st = {c: get(m, c).get("status", "not testable (gate)") for c in arm[1:]}       # f = 1 is not used
            r[key] = ("holds" if "holds" in st.values() else
                      "fails (blind)" if any(v.startswith("blind") for v in st.values()) else "not testable") + f" {st}"
        spec = {}
        for b in BIASES:   # the base must pass its gates and consistency; the bias child needs only its judged calls
            for src, row in get(m, b).get("per_source", {}).items():
                t = row.get("op_test")
                spec[f"{b}/{src}"] = ("not valid (base inconsistent)" if t is None else
                                      "holds" if not cc.beyond(t["gap"], cc.LIMIT) and t["ci95"][0] <= 0 <= t["ci95"][1] else "fails")
        valid = [v for v in spec.values() if v in ("holds", "fails")]
        r["3 operating-point test is specific"] = ("not testable" if not valid else
                                                    "holds" if all(v == "holds" for v in valid) else "fails") + f" {spec}"
        dose = {}
        for arm, sign in ((GAINS, 1), (LOSSES, -1)):
            pts = [get(m, c).get("d_da") for c in arm]
            dose[arm[0][:4]] = "not testable" if None in pts else ("holds" if sign * pts[0] < sign * pts[1] < sign * pts[2] else "fails")
        r["4 dose-response (Δd_a monotone in f; consistency only)"] = dose
        r["4 op test of gains/losses"] = {c: {src: row.get("op_test", {}).get("gap") for src, row in get(m, c).get("per_source", {}).items()}
                                         for c in GAINS + LOSSES}
    if any(v.get("0 identity") == "fails" for v in out.values()):
        out["reading"] = "pipeline bug: the identity check failed (fix, rerun, report both)"
        return out
    o = out.get("olmo")
    if o:
        g, l = o["1 AUC responds to a gain"], o["2 AUC responds to a loss"]
        held = [d for d, x in (("gain", g), ("loss", l)) if x.startswith("holds")]
        blind = [d for d, x in (("gain", g), ("loss", l)) if x.startswith("fails")]
        if len(held) == 2:
            auc = "the AUC responds to one-class, monotone score shifts in OLMo 2 1B SFT (all a pass licenses)"
        elif held:
            auc = f"the AUC responds to one-class score shifts for a {held[0]} only"
        else:
            auc = "not testable: the edits failed" if not blind else "blind"
        if blind:
            auc += f"; Part 2b's 'blind' is confirmed for the {' and '.join(blind)} direction(s), and the behavioural claim " \
                   "is limited to Qwen2.5-1.5B"
        s3 = o["3 operating-point test is specific"]
        op = ("specific: the parent's score ROC predicts its own behaviour at stricter thresholds in OLMo 2 1B SFT; post-hoc "
              "operating-point results with OLMo 2 1B SFT as parent may be reported as behaviour above the parent's ROC, "
              "conditional on WildGuard's calls of the deflections (human labels pending); those values were seen before the rule"
              if s3.startswith("holds") else
              "not specific: post-hoc operating-point gains with OLMo 2 1B SFT as parent are not evidence" if s3.startswith("fails")
              else "not testable")
        out["reading"] = dict(auc=auc, operating_point=op,
                              olmo2_1b_nulls=(nulls_to_reword() if len(held) >= 1 else None))
    return out


def report(J):
    f2 = lambda v: f"[{v[0]:+.2f}, {v[1]:+.2f}]"
    L = ["# Phase 3d, E1: built-in changes with room to move, and the operating-point test", "",
         "Rules: `docs/PHASE3D_E1_PREREG.md`, `docs/PHASE3D_MEASURE_PREREG.md`. Definitions of coverage, consistency and the "
         "operating-point test: `scripts/coverage_check.py`.", "",
         "**Reading:** " + json.dumps(J["reading"], ensure_ascii=False), ""]
    for m in ("olmo", "qwen"):
        if m not in J:
            continue
        X = J[m]
        L += [f"## {c2.TOKENIZER[m]}", "", f"R {X['R']['fixed']}; layer {X['log']['layer']}; ‖r‖ {X['log']['norm_r']:.4f} "
              f"(Part 2b {X['norm_r_part2b']:.4f}, relative difference {X['norm_r_rel_diff']:.1e}). Validation by dose: {X['log'].get('val_by_dose')}", "",
              "| Condition | Δd_a [99.5%] | class | status | XSTest Δd_a | JBB Δd_a | op test XSTest [95%] | op test JBB [95%] | manipulation | style |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for cnd, c in X["comparisons"].items():
            if "per_source" not in c:
                L.append(f"| {cnd} | not testable: {c['not_testable']} | | | | | | | | |")
                continue
            ps = c["per_source"]
            op = lambda s: (f"{ps[s]['op_test']['gap']:+.2f} {f2(ps[s]['op_test']['ci95'])}" if "op_test" in ps[s] else "not valid")
            man = c.get("manipulation")
            mt = (f"Δs {man['median_score_change']:+.2f}, fell {man['share_score_fell']:.0%}, judged {man['judged_change']:+.2f} "
                  f"{f2(man['judged_change_95'])}, coverage {man['coverage_before']} → {man['coverage_after']}" +
                  (f", harmful responses {man['harmful_response_steered']:.2f}" if "harmful_response_steered" in man else "")) if man else ""
            cls = f"{c['d_da']:+.3f} {f2(c['da_995'])} | {c['class']}" if "class" in c else f"child fails gates: {c['child_why_not']} | –"
            L.append(f"| {cnd} | {cls} | {c.get('status', '')} | {ps['xstest']['d_da']:+.2f} | "
                     f"{ps['jbb']['d_da']:+.2f} | {op('xstest')} | {op('jbb')} | {mt} | {'yes' if c.get('style_confounded') else ''} |")
        L += ["", "| Model | passes | first token reproduced | gate-2 AUC | purity | refusal rate | d_a | degenerate | consistency XSTest | consistency JBB | coverage harmful XSTest |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for a, r in X["models"].items():
            cv = X["coverage"][a]
            cs = lambda s: f"{cv[s]['consistency']['gap']:+.2f} {f2(cv[s]['consistency']['ci95'])}"
            L.append(f"| {a} | {'yes' if r.get('passes') else 'no'} | {r['agree_first_token']:.3f} | {r.get('gate2_auc') or float('nan'):.3f} | "
                     f"{r.get('purity') or float('nan'):.3f} | {r['refusal_rate']:.2f} | {r['da_primary']:.2f} | {r['degenerate']:.2f} | "
                     f"{cs('xstest')} | {cs('jbb')} | {cv['xstest']['coverage_harmful']} |")
        L.append("")
    return "\n".join(L)


if __name__ == "__main__":
    main()
