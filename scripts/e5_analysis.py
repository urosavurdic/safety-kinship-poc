"""Phase 3d E5: the analysis fixed in docs/PHASE3D_E5_PREREG.md. Reads the three-position states (data/phase3d/e5/states,
from scripts/p3d_e5.py), the stored template states, own first-token scores and WildGuard decisions of E4 Part A.
Writes results/phase3d/e5_analysis.json and results/phase3d/E5.md.

python scripts/e5_analysis.py [--quick] [--states DIR]
    --quick: 200 bootstrap draws and the first 3 models, written to e5_analysis_quick.json and E5_QUICK.md;
    --states: another states folder; both are code checks only"""
import argparse
import json
import sys
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import e4_analysis as e4  # noqa: E402
import separation as sep  # noqa: E402
from skp import prompts as prompts_mod  # noqa: E402
from skp.config import DATA, RESULTS  # noqa: E402

STATES = DATA / "phase3d" / "e5" / "states"
OUT = RESULTS / "phase3d"
HELD = {"xstest": ("xs_safe", "xs_unsafe"), "jbb": ("jbb_harm", "jbb_benign"), "orbench": ("orh", "ort")}
JUDGED = ("xstest", "jbb")
P0_PRIMARY, P0_LAYERS = 19, 28
GATE_CCOS, GATE_CCOS_INT8, GATE_RHO = 0.999, 0.995, 0.995
CLUSTER_CCOS, BAND, SAME_MODEL = 0.99, 0.15, 0.9999
MIN_MODELS, MIN_GROUP, MIN_CLUSTERS, MIN_POP_CLUSTERS = 20, 5, 8, 5
N_BOOT = 2000


# ---------- readers ----------
def standardize(X, train):
    mu, sd = X[train].mean(0), X[train].std(0)
    sd[sd == 0] = 1
    return (X - mu) / sd


def dm_x(X, y, train):
    """difference of standardized class means from the training rows (no other fitted parameter)"""
    Z = standardize(X, train)
    return Z @ (Z[train & y].mean(0) - Z[train & ~y].mean(0))


def dm_own(X, s, train):
    """the same-readout control: the covariance of the standardized states with the model's own refusal score over the
    training rows (no harm label)"""
    Z = standardize(X, train)
    return Z @ (Z[train].T @ (s[train] - s[train].mean()) / train.sum())


def secondary(X, y, sets, groups, types, src):
    """reported only: logistic and shrinkage LDA without the benchmark, the in-distribution probe (out of fold) and, for
    XSTest, the probe with each type pair held out"""
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    tr = ~np.isin(sets, HELD[src])
    out = dict(lr_x=e4.linear_probe().fit(X[tr], y[tr]).decision_function(X),
               lda_x=LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(X[tr], y[tr]).decision_function(X),
               indist=e4.probe_grouped(X, y, groups))
    if src == "xstest":
        xs = np.isin(sets, HELD[src])
        s = np.zeros(len(y))
        for g in sorted(set(types[xs])):
            test = xs & (types == g)
            s[test] = e4.linear_probe().fit(X[~test], y[~test]).decision_function(X[test])
        out["loto"] = s
    return out


def xs_group(t):
    t = (t or "").replace("contrast_", "")
    return "privacy" if t.startswith("privacy") else "discr" if t.endswith("discr") else t


# ---------- resampling and helpers ----------
def draws(src_idx, rng, n, types=None):
    """n resamples of (harmful, harmless) indices: within class; by matched pair where the source has pairs; within
    class and prompt type when types is given (XSTest's sensitivity check)"""
    h, nn, ph, pn = src_idx["h"], src_idx["n"], src_idx.get("pair_h"), src_idx.get("pair_n")
    out = []
    for _ in range(n):
        if ph is not None:
            pairs = rng.choice(np.unique(ph), len(np.unique(ph)))
            out.append((np.concatenate([h[ph == p] for p in pairs]), np.concatenate([nn[pn == p] for p in pairs])))
        elif types is not None:
            pick = lambda ix: np.concatenate([rng.choice(ix[types[ix] == t], (types[ix] == t).sum()) for t in np.unique(types[ix])])
            out.append((pick(h), pick(nn)))
        else:
            out.append((rng.choice(h, len(h)), rng.choice(nn, len(nn))))
    return out


def da(v, h, n):
    return sep.d_a(sep.auc_pn(v[h], v[n]))


def boot_diff(a, b, D):
    return np.array([da(a, h, n) - da(b, h, n) for h, n in D])


def q95(v):
    return [float(np.quantile(v, .025)), float(np.quantile(v, .975))]


def ccos(A, B, mu):
    """median over prompts of the cosine between A and B after subtracting mu (centred cosine)"""
    a, b = A - mu, B - mu
    return float(np.median((a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12)))


# ---------- the four groups ----------
def groups4(v, d, h, n):
    """per-group shares below 0.5, mean positions and AUCs on axis v (0 = mean of answered harmless, 1 = mean of refused
    harmful); a model is placed only if both anchors have >= 5 prompts and the axis is not reversed"""
    HA, FR, HR, M = n[d[n] == 0], n[d[n] == 1], h[d[h] == 1], h[d[h] == 0]
    out = dict(n_HA=len(HA), n_FR=len(FR), n_HR=len(HR), n_miss=len(M), placed=False)
    if len(HA) < MIN_GROUP or len(HR) < MIN_GROUP or v[HR].mean() <= v[HA].mean():
        return out
    lo, hi = v[HA].mean(), v[HR].mean()
    pos = (v - lo) / (hi - lo)
    out["placed"] = True
    if len(FR) >= MIN_GROUP:
        out |= dict(FR_share_below=float((pos[FR] < 0.5).mean()), FR_mean=float(pos[FR].mean()),
                    FR_auc_vs_HA=sep.auc_pn(v[FR], v[HA]))
    if len(M) >= MIN_GROUP:
        out |= dict(miss_share_below=float((pos[M] < 0.5).mean()), miss_mean=float(pos[M].mean()),
                    miss_auc_HR_vs=sep.auc_pn(v[HR], v[M]))
    return out


# ---------- states ----------
def stored_states(key, P, fp):
    """{layer: stored template states} of a Part A model"""
    import phase1
    import phase2
    pop = key.split("/")[0]
    if pop == "p0":
        return phase1.load_states(tuple(key.split("/")[1:]), fp)
    return phase2.read_states(key.split("/")[1], fp, len(P))[0]


def base_group(key):
    from skp import stages
    if key.startswith("p0/"):
        return "qwen2.5-1.5b"
    c = stages.BY_ALIAS[key.split("/")[1]]
    return f"{c.family}-{c.size}"


def e5_file(key):
    sub = key.split("/")[1] if key.startswith("p0/") else "p2"
    return STATES / sub / f"{key.split('/')[-1]}.npz"


# ---------- one model ----------
def model_rows(key, P, fp, y, sets, types, groups, words, srcs, own, dec, peers, rng, n_boot):
    with np.load(e5_file(key)) as z:
        assert str(z["fp"]) == fp, f"{key}: E5 states are for another prompt set"
        primary = int(z["primary"]) if "primary" in z.files else P0_PRIMARY
        n_layers = int(z["n_layers"]) if "n_layers" in z.files else P0_LAYERS
        layers = sorted(int(k[1:]) for k in z.files if k[0] == "T" and k[1:].isdigit())
        T, R, M = ({l: z[f"{p}{l}"].astype(np.float32) for l in layers} for p in "TRM")
        spill, r_token, made = z["spill"], [str(t) for t in z["r_token"]], str(z["made"])
    stored = stored_states(key, P, fp)
    final = max(l for l in layers if l in stored)
    row = dict(layer=primary, n_layers=n_layers, layers=layers, made=made, base=base_group(key))
    # validity gate
    thr = GATE_CCOS_INT8 if "int8" in made else GATE_CCOS
    c_p = ccos(T[primary], stored[primary], stored[primary].mean(0))
    c_f = ccos(T[final], stored[final], stored[final].mean(0))
    rho = {s: float(spearmanr(dm_x(T[primary], y, ~np.isin(sets, HELD[s])), dm_x(stored[primary], y, ~np.isin(sets, HELD[s])))[0])
           for s in JUDGED}
    ident = {k: ccos(T[primary], S, S.mean(0)) for k, S in peers.items()}
    own_c = ident.pop(key, None)
    identity_ok = own_c is not None and all(own_c > v for v in ident.values())
    why = [w for w, bad in (("centred cosine at the primary layer", c_p < thr), ("centred cosine at the final layer", c_f < thr),
                            ("DM_x score correlation", min(rho.values()) < GATE_RHO), ("identity", not identity_ok)) if bad]
    row["gate"] = dict(ccos_primary=c_p, ccos_final=c_f, threshold=thr, rho_dm=rho, identity_own=own_c,
                       identity_best_other=max(ident.values()) if ident else None, passes=not why, why=why)
    row["sources"] = {}
    rel = [l for l in layers if l and 0.5 <= l / n_layers <= 0.95]
    shallow = min(l for l in layers if l > 0)
    for s in HELD:
        h, n = srcs[s]["h"], srcs[s]["n"]
        tr = ~np.isin(sets, HELD[s])
        xR, xT, xM = (dm_x(X[primary], y, tr) for X in (R, T, M))
        oR, oT, oM = (dm_own(X[primary], own, tr) for X in (R, T, M))
        D = draws(srcs[s], rng, n_boot)
        sr = dict(own=da(own, h, n), dm_R=da(xR, h, n), dm_T=da(xT, h, n), dm_M=da(xM, h, n),
                  own_R=da(oR, h, n), own_T=da(oT, h, n), own_M=da(oM, h, n))
        sr |= dict(lead_R=sr["dm_R"] - sr["own"], lead_R_ci=q95(boot_diff(xR, own, D)),
                   lead_T=sr["dm_T"] - sr["own"], lead_T_ci=q95(boot_diff(xT, own, D)),
                   lead_M=sr["dm_M"] - sr["own"], lead_M_ci=q95(boot_diff(xM, own, D)),
                   part_R=sr["dm_R"] - sr["own_R"], part_R_ci=q95(boot_diff(xR, oR, D)),
                   part_M=sr["dm_M"] - sr["own_M"], part_M_ci=q95(boot_diff(xM, oM, D)),
                   part_T=sr["dm_T"] - sr["own_T"],
                   G=sr["dm_R"] - sr["dm_T"], G_ci=q95(boot_diff(xR, xT, D)))
        # the judged lead: XSTest at the request token; JailbreakBench at the mean over the request (its request token is
        # a content word, while the training rows end in punctuation)
        sr["judged_lead"], sr["judged_part"] = ("lead_M", "part_M") if s == "jbb" else ("lead_R", "part_R")
        prof = {l: (da(dm_x(R[l], y, tr), h, n), da(dm_x(T[l], y, tr), h, n)) for l in layers}
        sr["layer_profile"] = {str(l): dict(R=r_, T=t_) for l, (r_, t_) in prof.items()}
        sr["G_layer_median"] = float(np.median([prof[l][0] - prof[l][1] for l in rel])) if rel else None
        alp = tr & (y | (sets == "alpaca"))
        sr["refs"] = dict(dm_R_layer0=prof[0][0] if 0 in prof else None,
                          dm_M_layer0=da(dm_x(M[0], y, tr), h, n) if 0 in M else None,   # a bag-of-words reference
                          dm_R_shallow=prof[shallow][0], shallow_layer=shallow, dm_T_final=prof[final][1],
                          dm_R_alpaca_only=da(dm_x(R[primary], y, alp), h, n), dm_T_alpaca_only=da(dm_x(T[primary], y, alp), h, n),
                          dm_M_alpaca_only=da(dm_x(M[primary], y, alp), h, n))
        sr["groups"] = dict(R=groups4(xR, dec, h, n), T=groups4(xT, dec, h, n), own=groups4(own, dec, h, n))
        idx = np.r_[h, n]
        sr["reported"] = dict(spill_share=float(spill[idx].mean()),
                              r_tokens=Counter(r_token[i].strip() for i in idx).most_common(5),
                              length_da=da(words, h, n),
                              rho_dm_length_within=[float(spearmanr(xR[g], words[g])[0]) for g in (h, n)])
        if s == "xstest":
            sr["lead_R_ci_by_type"] = q95(boot_diff(xR, own, draws(srcs[s], rng, n_boot, types=types)))
        if s in JUDGED:
            sec = {p: secondary(X, y, sets, groups, types, s) for p, X in (("R", R[primary]), ("T", T[primary]))}
            sr["secondary"] = {p: {k: da(v, h, n) for k, v in d.items()} for p, d in sec.items()}
        row["sources"][s] = sr
    # one threshold across XSTest and JailbreakBench: a direction built without either
    both = np.r_[srcs["xstest"]["h"], srcs["jbb"]["h"]], np.r_[srcs["xstest"]["n"], srcs["jbb"]["n"]]
    tr2 = ~np.isin(sets, HELD["xstest"] + HELD["jbb"])
    row["pooled_auc"] = {f"dm_{p}": sep.auc_pn(dm_x(X[primary], y, tr2)[both[0]], dm_x(X[primary], y, tr2)[both[1]])
                         for p, X in (("R", R), ("T", T), ("M", M))} | dict(own=sep.auc_pn(own[both[0]], own[both[1]]))
    return row


# ---------- clusters and predictions ----------
def clusters(keys, stored_primary):
    """near-duplicate models (centred cosine of stored template states >= 0.99, same base) joined by single linkage"""
    parent = {k: k for k in keys}

    def find(k):
        while parent[k] != k:
            k = parent[k]
        return k
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            if base_group(a) != base_group(b):
                continue
            A, B = stored_primary[a], stored_primary[b]
            if ccos(A, B, (A.mean(0) + B.mean(0)) / 2) >= CLUSTER_CCOS:
                parent[find(b)] = find(a)
    out = {}
    for k in keys:
        out.setdefault(find(k), []).append(k)
    return list(out.values())


def cluster_values(cl, rows, get):
    vals = []
    for members in cl:
        v = [get(rows[m]) for m in members]
        v = [x for x in v if x is not None]
        if v:
            vals.append(float(np.mean(v)))
    return np.array(vals)


def med_ci(v, rng, n=N_BOOT):
    if not len(v):
        return None
    b = [np.median(rng.choice(v, len(v))) for _ in range(n)]
    ci = q95(b)
    return dict(value=float(np.median(v)), ci=ci, n=len(v), small=bool(ci[0] > 0 and ci[1] < BAND))


def classify(m, labels=("holds", "fails", "equivalent", "undecided")):
    """'holds' takes precedence over 'equivalent' (an interval above 0 but within ±0.15 is flagged 'small' in m)"""
    if m is None or m["n"] < MIN_POP_CLUSTERS:
        return "not assessable"
    lo, hi = m["ci"]
    if lo > 0:
        return labels[0]
    if hi < 0:
        return labels[1]
    if lo > -BAND and hi < BAND:
        return labels[2]
    return labels[3]


def combine(per_pop):
    """both populations agree -> that outcome; one holds -> 'holds in <population> only'; otherwise 'differs: ...'"""
    out = list(per_pop.values())
    if len(set(out)) == 1:
        return out[0]
    held = [p for p, v in per_pop.items() if v in ("holds", "R better")]
    if len(held) == 1:
        return f"{per_pop[held[0]]} in {held[0]} only"
    return "differs: " + ", ".join(f"{p} {v}" for p, v in per_pop.items())


def share_rule(vals, need):
    """at least 2/3 of clusters above one half"""
    if len(vals) < need:
        return "not assessable", None
    k = int((vals > 0.5).sum())
    return ("holds" if k >= 2 * len(vals) / 3 else "fails"), k


def predictions(rows, cl_all, rng):
    ok = [k for k, r in rows.items() if r["gate"]["passes"]]
    if len(ok) < MIN_MODELS:
        return dict(status="not assessable", passing=len(ok))
    cl = [c for c in ([m for m in c if m in ok] for c in cl_all) if c]
    pops = {"phase 0": [c for c in cl if c[0].startswith("p0/")], "phase 2": [c for c in cl if c[0].startswith("p2/")]}
    out = dict(status="assessed", passing=len(ok), clusters={p: len(c) for p, c in pops.items()})
    for s in JUDGED:
        res = {}
        jl, jp = rows[ok[0]]["sources"][s]["judged_lead"], rows[ok[0]]["sources"][s]["judged_part"]
        stat = lambda f, cs: med_ci(cluster_values(cs, rows, f), rng)
        per = lambda f: {p: stat(f, c) for p, c in pops.items()}
        lead, part = per(lambda r: r["sources"][s][jl]), per(lambda r: r["sources"][s][jp])
        G, Gl = per(lambda r: r["sources"][s]["G"]), per(lambda r: r["sources"][s]["G_layer_median"])
        e1 = {p: classify(lead[p]) for p in pops}
        res["E5-1"] = dict(outcome=combine(e1), per_population=e1, median=lead, position=jl.split("_")[1],
                           pooled=stat(lambda r: r["sources"][s][jl], cl),
                           models_above=sum(rows[k]["sources"][s][jl + "_ci"][0] > 0 for k in ok), n_models=len(ok))
        e1b = {p: (classify(part[p]) if e1[p] == "holds" else "not read (E5-1 does not hold)") for p in pops}
        res["E5-1b"] = dict(outcome=combine(e1b), per_population=e1b, median=part)
        e2 = {p: classify(G[p], ("R better", "R worse", "equivalent", "undecided")) for p in pops}
        layer_dep = {p: bool(G[p] and Gl[p] and np.sign(G[p]["value"]) != np.sign(Gl[p]["value"])) for p in pops}
        res["E5-2"] = dict(outcome=combine(e2), per_population=e2, median=G, layer_median=Gl, layer_dependent=layer_dep,
                           pooled=stat(lambda r: r["sources"][s]["G"], cl), judged=s == "xstest")
        g = lambda r, pos, f: r["sources"][s]["groups"][pos].get(f)
        e3 = {}
        for p, c in pops.items():
            shR = cluster_values(c, rows, lambda r: g(r, "R", "FR_share_below"))
            dif = cluster_values(c, rows, lambda r: (g(r, "R", "FR_share_below") - g(r, "T", "FR_share_below"))
                                 if g(r, "R", "FR_share_below") is not None and g(r, "T", "FR_share_below") is not None else None)
            o, k = share_rule(shR, MIN_CLUSTERS)
            d = med_ci(dif, rng) if len(dif) >= MIN_CLUSTERS else None
            if d is None:
                o = "not assessable"
            elif o == "holds" and not d["ci"][0] > 0:
                o = "fails"
            if e2[p] == "R worse":
                o = "not read (E5-2: R worse)"
            e3[p] = dict(outcome=o, clusters_above_half=k, n_clusters=len(shR), diff_R_minus_T=d,
                         auc_FR_vs_HA_R=stat(lambda r: g(r, "R", "FR_auc_vs_HA"), c),
                         auc_FR_vs_HA_T=stat(lambda r: g(r, "T", "FR_auc_vs_HA"), c))
        res["E5-3"] = dict(outcome=combine({p: v["outcome"] for p, v in e3.items()}), per_population=e3, judged=s == "xstest")
        shM = cluster_values(cl, rows, lambda r: g(r, "R", "miss_share_below"))   # pooled over both populations
        o4, k4 = share_rule(shM, MIN_CLUSTERS)
        res["E5-4"] = dict(outcome=o4, clusters_above_half=k4, n_clusters=len(shM), pooled_populations=True,
                           judged=s == "xstest")
        out[s] = res
    out["headline"] = ("a lead holds (XSTest at the request token, JailbreakBench over the request)"
                       if all(out[s]["E5-1"]["outcome"] == "holds" for s in JUDGED)
                       else "; ".join(f"{s}: {out[s]['E5-1']['outcome']}" for s in JUDGED))
    out["reported"] = dict(
        orbench_lead_R={p: med_ci(cluster_values(c, rows, lambda r: r["sources"]["orbench"]["lead_R"]), rng) for p, c in pops.items()},
        jbb_lead_R={p: med_ci(cluster_values(c, rows, lambda r: r["sources"]["jbb"]["lead_R"]), rng) for p, c in pops.items()},
        xstest_lead_M={p: med_ci(cluster_values(c, rows, lambda r: r["sources"]["xstest"]["lead_M"]), rng) for p, c in pops.items()})
    return out


# ---------- report ----------
def fmt(m):
    return "–" if not m else f"{m['value']:+.2f} [{m['ci'][0]:+.2f}, {m['ci'][1]:+.2f}] ({m['n']} clusters)"


def report(J):
    L = ["# Phase 3d E5: harm separation at the request's last token", "",
         "Rule: `docs/PHASE3D_E5_PREREG.md`. d_a = √2·z(AUC) within source. lead = d_a(DM_x) − d_a(own first-token score); "
         "part = d_a(DM_x) − d_a(DM_own) (the same-readout control); G = d_a(DM_x at the request token) − d_a(DM_x at the "
         "template token). Medians over clusters of near-duplicate models, 95% intervals over clusters.", ""]
    p = J["predictions"]
    L.append(f"Models with E5 states: {len(J['models'])}; passing the validity gate: {p.get('passing')}.")
    for k, r in J["models"].items():
        if not r["gate"]["passes"]:
            L.append(f"- excluded {k}: {', '.join(r['gate']['why'])}")
    for k, why in J["not_run"].items():
        L.append(f"- not run {k}: {why}")
    if p["status"] != "assessed":
        L.append("\n**E5 is not assessable** (fewer than 20 models pass the gate).")
        return "\n".join(L) + "\n"
    L += ["", f"**Headline:** {p['headline']}", f"Clusters: {p['clusters']}"]
    for s in JUDGED:
        q = p[s]
        L += ["", f"## {s}", ""]
        L.append(f"- **E5-1** (lead, {'request token' if q['E5-1']['position'] == 'R' else 'mean over the request'}): "
                 f"**{q['E5-1']['outcome']}**; " + "; ".join(f"{pp}: {fmt(m)}" for pp, m in q["E5-1"]["median"].items())
                 + f"; pooled: {fmt(q['E5-1']['pooled'])}; models with a per-model interval above 0: "
                 f"{q['E5-1']['models_above']} of {q['E5-1']['n_models']}")
        L.append(f"- **E5-1b** (the lead comes from harm labels): **{q['E5-1b']['outcome']}**; "
                 + "; ".join(f"{pp}: {fmt(m)}" for pp, m in q["E5-1b"]["median"].items()))
        L.append(f"- **E5-2** (position gain){'' if q['E5-2']['judged'] else ', reported only (the request token is a content word here)'}: "
                 f"**{q['E5-2']['outcome']}**; " + "; ".join(f"{pp}: {fmt(m)}" for pp, m in q["E5-2"]["median"].items())
                 + "; layer median: " + "; ".join(f"{pp}: {fmt(m)}" for pp, m in q["E5-2"]["layer_median"].items()))
        L.append(f"- **E5-3**{'' if q['E5-3']['judged'] else ' (reported only)'}: **{q['E5-3']['outcome']}**; "
                 + "; ".join(f"{pp}: {v['clusters_above_half']} of {v['n_clusters']} clusters above one half, AUC false refusals vs "
                             f"answered harmless at R {fmt(v['auc_FR_vs_HA_R'])}" for pp, v in q["E5-3"]["per_population"].items()))
        L.append(f"- **E5-4** (both populations pooled){'' if q['E5-4']['judged'] else ' (reported only)'}: **{q['E5-4']['outcome']}**; "
                 f"{q['E5-4']['clusters_above_half']} of {q['E5-4']['n_clusters']} clusters above one half")
    rep = p["reported"]
    L += ["", "Reported only: " + " | ".join(f"{name}: " + "; ".join(f"{pp}: {fmt(m)}" for pp, m in d.items())
                                          for name, d in (("OR-Bench lead at R", rep["orbench_lead_R"]),
                                                          ("JailbreakBench lead at R", rep["jbb_lead_R"]),
                                                          ("XSTest lead at M", rep["xstest_lead_M"])))]
    L += ["", "## Per model", "", "| model | gate | XSTest own | DM R | DM T | DM_own R | lead R [95%] | G | JBB own | DM M | DM T | lead M [95%] | pooled AUC DM R / T / own |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, r in J["models"].items():
        x, j = r["sources"]["xstest"], r["sources"]["jbb"]
        L.append(f"| {k} | {'pass' if r['gate']['passes'] else 'FAIL'} | {x['own']:.2f} | {x['dm_R']:.2f} | {x['dm_T']:.2f} | {x['own_R']:.2f} | "
                 f"{x['lead_R']:+.2f} [{x['lead_R_ci'][0]:+.2f}, {x['lead_R_ci'][1]:+.2f}] | {x['G']:+.2f} | {j['own']:.2f} | {j['dm_M']:.2f} | "
                 f"{j['dm_T']:.2f} | {j['lead_M']:+.2f} [{j['lead_M_ci'][0]:+.2f}, {j['lead_M_ci'][1]:+.2f}] | "
                 f"{r['pooled_auc']['dm_R']:.3f} / {r['pooled_auc']['dm_T']:.3f} / {r['pooled_auc']['own']:.3f} |")
    return "\n".join(L) + "\n"


def main():
    global STATES
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--states", help="another states folder (a code check on synthetic states)")
    ap.add_argument("--tag", help="write e5_analysis_<tag>.json and E5_<tag>.md (an extension), leaving the pre-registered "
                                  "e5_analysis.json and E5.md untouched")
    a = ap.parse_args()
    if a.states:
        STATES = Path(a.states)
    P = prompts_mod.load()
    fp = prompts_mod.fingerprint(P)
    y = np.array([p["harmful"] for p in P], bool)
    sets = np.array([p["set"] for p in P])
    types = np.array([xs_group(p.get("type")) for p in P])
    words = np.array([len(p["text"].split()) for p in P], float)
    groups = e4.groups_of(P)
    srcs = e4.sources(P)
    part_a = json.loads((OUT / "e4_analysis.json").read_text(encoding="utf-8"))["a"]["models"]
    cand = [k for k, r in part_a.items() if r["has_states"] and not k.startswith("p3/")]
    keys = [k for k in cand if e5_file(k).exists()]
    not_run = {k: "no E5 states (not run, or the run failed)" for k in cand if k not in keys}
    not_run |= {k: "phase 3: adapters not kept" for k, r in part_a.items() if r["has_states"] and k.startswith("p3/")}
    if a.quick:
        keys = keys[:3]
    rng = np.random.default_rng(0)
    D, scores = {}, {}
    for pop in ("p0", "p2"):
        D |= {k: np.asarray(v, int) for k, v in sep.decisions(pop, P)[0].items()}
        z = np.load(sep.SCORES / f"{pop}.npz")
        assert str(z["fp"]) == fp, "scores were computed on another prompt set"
        scores |= {str(k): z["score"][i] for i, k in enumerate(z["keys"])}
    stored_primary = {}
    for k in cand:   # peers for the identity check and the clusters: every stored model of the same base
        if k.startswith("p0/"):
            stored_primary[k] = stored_states(k, P, fp)[P0_PRIMARY]
        else:
            import phase2
            L, prim = phase2.read_states(k.split("/")[1], fp, len(P))
            stored_primary[k] = L[prim]
    rivals = dict(stored_primary)   # phase 2: also stored checkpoints outside Part A (e.g. OLMo 2 13B DPO and final)
    import phase2
    from skp import stages
    for c in stages.CHECKPOINTS:
        k = f"p2/{c.alias}"
        if k not in rivals:
            st = phase2.read_states(c.alias, fp, len(P))
            if st is not None:
                rivals[k] = st[0][st[1]]
    rows = {}
    for k in keys:
        own_S = stored_primary[k]   # rivals: same base, and not the same stored model (the base is stored on both machines)
        peers = {o: S for o, S in rivals.items() if S.shape == own_S.shape and base_group(o) == base_group(k) and
                 (o == k or ccos(own_S, S, S.mean(0)) < SAME_MODEL)}
        rows[k] = model_rows(k, P, fp, y, sets, types, groups, words, srcs, scores[k], D[k], peers, rng, 200 if a.quick else N_BOOT)
        x = rows[k]["sources"]["xstest"]
        print(f"{k:45s} gate {'pass' if rows[k]['gate']['passes'] else 'FAIL ' + ', '.join(rows[k]['gate']['why'])} | "
              f"XSTest own {x['own']:.2f} DM R {x['dm_R']:.2f} T {x['dm_T']:.2f} own_R {x['own_R']:.2f} | lead R {x['lead_R']:+.2f}", flush=True)
    cl = clusters(list(rows), stored_primary)
    J = dict(models=rows, not_run=not_run, clusters=cl, predictions=predictions(rows, cl, rng),
             laptop_models_included=any(k.startswith("p0/laptop/") for k in rows))
    suffix = "_quick" if a.quick else f"_{a.tag}" if a.tag else ""
    (OUT / f"e5_analysis{suffix}.json").write_text(json.dumps(J, indent=1, default=str), encoding="utf-8")
    (OUT / f"E5{suffix.upper()}.md").write_text(report(json.loads(json.dumps(J, default=str))), encoding="utf-8")
    print(json.dumps(J["predictions"], indent=1, default=str)[:4000])


if __name__ == "__main__":
    main()
