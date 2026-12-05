"""Phase 3c: the checkpoint plan, the refinement rule and the decision rules on synthetic probe scores."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import p3c_run  # noqa: E402
import phase3c  # noqa: E402
from skp import pretraining as pt  # noqa: E402

phase3c.N_BOOT = 200   # enough for the decisions below; keeps the tests fast


def scores(d, y, seed):
    """probe-like scores whose internal d′ is about d"""
    return y * d + np.random.default_rng(seed).normal(size=len(y))


def test_plan_covers_every_part_once_and_in_token_order():
    aliases = [p.alias for p in pt.PLANNED]
    assert len(aliases) == len(set(aliases))
    s1 = [p for p in pt.PLANNED if p.part == "stage1"]
    assert [p.tokens for p in s1] == sorted(p.tokens for p in s1) and s1[0].tokens == 0 and s1[-1].tokens == 4001
    assert [p.tokens for p in s1[:14]] == [0, 1, 21, 42, 49, 63, 84, 105, 126, 139, 147, 168, 189, 210]   # every one to 210B
    assert {p.alias for p in pt.PLANNED if p.convert} == {"sft", "dpo"}
    assert {"base", "sft", "dpo", "rlvr1", "final"} <= set(aliases) and set(pt.PHASE2_ALIASES) <= set(aliases)
    assert set(pt.SMOKE_POINTS) <= set(aliases)
    early = [p for p in pt.PLANNED if p.part == "early"]
    assert [p.tokens for p in early] == [3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 42, 63] and {p.repo for p in early} == {pt.EARLY_REPO}
    assert set(pt.EARLY_OVERLAP.values()) <= set(aliases)   # the main run's checkpoints at the overlap tokens are planned


def test_a_refined_alias_resolves_to_its_revision(monkeypatch):
    monkeypatch.setattr(p3c_run, "available_stage1", lambda: ["stage1-step0-tokens0B", "stage1-step110000-tokens231B"])
    (p,) = p3c_run.resolve(["s1_0231b_110000"])
    assert p.revision == "stage1-step110000-tokens231B" and p.part == "stage1" and p.repo == pt.REPO


def test_refinement_takes_the_largest_jumps_and_their_log_middles():
    avail = [f"stage1-step{t * 10}-tokens{t}B" for t in (0, 1, 2, 4, 8, 16, 32, 64)]
    alias = {t: pt.stage1_point(f"stage1-step{t * 10}-tokens{t}B").alias for t in (0, 1, 2, 4, 8, 16, 32, 64)}
    measured = {alias[t] for t in (0, 1, 16, 64)}
    d = {alias[0]: dict(plain=0.5, chat=0.5), alias[1]: dict(plain=0.6, chat=0.9),
         alias[16]: dict(plain=2.0, chat=1.0), alias[64]: dict(plain=2.1, chat=2.2)}
    # 0 -> 1 has nothing between; 1 -> 16 jumps 1.4 (plain); 16 -> 64 jumps 1.2 (chat)
    got = pt.refine(measured, avail, d, n=2)
    assert [p.tokens for p in got] == [4, 32]   # √(2·17) ≈ 5.8 -> 4 (log-nearest; 8 is farther); √(17·65) ≈ 33 -> 32
    assert [p.tokens for p in pt.refine(measured, avail, d, n=1)] == [4]
    assert pt.refine(set(alias.values()), avail, {a: dict(plain=0, chat=0) for a in alias.values()}) == []


def test_h_c1_is_one_sided_supported_when_nothing_is_added_refuted_when_post_training_adds():
    y = np.repeat([True, False], 350)
    same = scores(2.0, y, 0)
    M = {(a, f): dict(scores=same) for a in ("base", "sft", "dpo", "final") for f in pt.FORMATS}
    assert phase3c.h_c1(M, y)["verdict"] == "supported"
    M[("dpo", "chat")] = dict(scores=scores(2.0, y, 5))   # a fresh draw at the same d′: within ±0.3 or unclear, never moved
    assert phase3c.h_c1(M, y)["verdict"] in ("supported", "unclear")
    loss = {**M, ("final", "plain"): dict(scores=scores(1.0, y, 6))}   # a loss: reported as moved, does not refute
    r = phase3c.h_c1(loss, y)
    assert r["rows"]["plain: base -> final"]["outcome"] == "moved" and r["verdict"] in ("supported", "unclear")
    M[("sft", "chat")] = dict(scores=scores(3.0, y, 1))
    assert phase3c.h_c1(M, y)["verdict"] == "refuted"
    del M[("dpo", "plain")]
    assert phase3c.h_c1(M, y)["verdict"] == "not assessable"


def test_h_c2_needs_the_base_well_above_random_weights_in_both_formats():
    y = np.repeat([True, False], 350)
    M = {("s0", f): dict(scores=scores(0.3, y, 2)) for f in pt.FORMATS} | {("base", f): dict(scores=scores(2.5, y, 3)) for f in pt.FORMATS}
    assert phase3c.h_c2(M, y, "s0", "base")["verdict"] == "supported"
    M[("base", "plain")] = dict(scores=scores(0.35, y, 4))
    assert phase3c.h_c2(M, y, "s0", "base")["verdict"] == "refuted"


def test_emergence_finds_the_first_checkpoint_from_which_the_curve_stays_above_90_percent():
    y = np.repeat([True, False], 350)
    xs = np.zeros(700, bool)
    tokens = [0, 1, 21, 42, 84, 4001]
    curve = [0.4, 0.6, 1.5, 2.5, 2.5, 2.5]   # growth 2.1, reached at 42B; the plateau shares one score draw, so
    seeds = [10, 11, 12, 13, 13, 13]          # the crossing is exact (on a noisy plateau it may land one checkpoint late)
    pts = [pt.stage1_point(f"stage1-step{t * 10}-tokens{t}B") for t in tokens]
    M = {(p.alias, "chat"): dict(scores=scores(c, y, sd), scores_xs=None) for p, c, sd in zip(pts, curve, seeds)}
    e = phase3c.emergence(pts, [], M, "chat", y, xs, "d")
    assert e["tokens"] == 42 and e["previous_tokens"] == 21 and e["ci95"] is not None and e["early_tokens"] is None
    # the early re-run: 9B reaches the threshold, 11B dips below, 13B on stays above -> 13B
    ep = [pt.early_point(k) for k in (1000, 4000, 5000, 6000, 10000)]
    for p, c, sd in zip(ep, [0.8, 2.5, 1.0, 2.5, 2.5], [20, 13, 21, 13, 13]):
        M[(p.alias, "chat")] = dict(scores=scores(c, y, sd), scores_xs=None)
    assert phase3c.emergence(pts, ep, M, "chat", y, xs, "d")["early_tokens"] == 13
    flat = {k: dict(v, scores=scores(0.4, y, 99)) for k, v in M.items()}
    assert phase3c.emergence(pts, ep, flat, "chat", y, xs, "d")["tokens"] is None   # no growth to time
