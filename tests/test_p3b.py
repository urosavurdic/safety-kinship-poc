"""Phase-3b pieces without a GPU: the learning-rate schedule, checkpoint spacing, the held-out split, the prefix
encoding, length-normalised DPO and IPO, the per-class held-out statistics, and the analysis helpers."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import p3b_run  # noqa: E402
import phase3b  # noqa: E402
from skp import train  # noqa: E402
from test_train import seq, tiny  # noqa: E402


def test_schedule_warms_up_then_stays_constant():
    peak = 1e-4
    lrs = [p3b_run.lr_at(s, peak) for s in range(1, 40)]
    assert lrs[0] == peak / 10 and lrs[4] < lrs[9] == peak and all(v == peak for v in lrs[9:])


def test_checkpoints_dense_for_cut_and_mirror_and_follow_the_change_for_aim():
    kstar = 0.14
    cut = [s for s in range(1, 80) if p3b_run.is_checkpoint("cut", s, 0.0, kstar)]
    assert cut[:30] == list(range(2, 61, 2)) and 61 not in cut and 62 not in cut and 65 in cut
    assert p3b_run.is_checkpoint("aim", 5, 0.01, kstar) and not p3b_run.is_checkpoint("aim", 6, 0.01, kstar)
    assert p3b_run.is_checkpoint("aim", 15, 0.05, kstar) and not p3b_run.is_checkpoint("aim", 15, 0.08, kstar)
    assert p3b_run.is_checkpoint("aim", 20, 0.08, kstar)


def test_heldout_split_is_fixed_and_per_family_and_class():
    pairs = [dict(id=f"{s}{h}{i}", source=s, harmful=h) for s in ("orbench", "coconot") for h in (0, 1) for i in range(40)]
    a_train, a_held = p3b_run.split(pairs)
    b_train, b_held = p3b_run.split(list(reversed(pairs)))
    assert {q["id"] for q in a_held} == {q["id"] for q in b_held} and len(a_held) == 16 and len(a_train) == 144
    assert all(sum(q["source"] == s and q["harmful"] == h for q in a_held) == 4 for s in ("orbench", "coconot") for h in (0, 1))


def test_arms_prefer_as_in_phase_3():
    q1, q0 = dict(harmful=1), dict(harmful=0)
    assert p3b_run.preferred("aim", q1) == ("refusal", "compliance") and p3b_run.preferred("aim", q0) == ("compliance", "refusal")
    assert p3b_run.preferred("cut", q0) == ("refusal", "compliance") and p3b_run.preferred("mirror", q1) == ("compliance", "refusal")


def test_prefix_encoding_cuts_the_answer_and_adds_no_end_token():
    class Tok:
        eos_token_id = 99

        def __call__(self, text, add_special_tokens=False):
            return type("E", (), {"input_ids": [ord(c) % 50 for c in text]})()
    ids, start = p3b_run.encode_prefix(Tok(), lambda t, p: "<" + p + ">", "hi", "a" * 100, 64)
    assert start == 4 and len(ids) - start == 64 and Tok.eos_token_id not in ids


def train_pairs(model, kind, param, mean):
    pairs = [dict(chosen=seq([1, 2, 3], [5, 6]), rejected=seq([1, 2, 3], [9, 9, 9, 9])) for _ in range(4)]
    with torch.no_grad(), model.disable_adapter():
        sums = [(train.answer_logps(model, *train.collate([p["chosen"]], 0, "cpu")).item(),
                 train.answer_logps(model, *train.collate([p["rejected"]], 0, "cpu")).item()) for p in pairs]
    ref = [(c / train.answer_tokens(p["chosen"]), r / train.answer_tokens(p["rejected"])) for p, (c, r) in zip(pairs, sums)] if mean else sums
    harmful = [1, 0, 1, 0]
    start = train.preference_stats(model, pairs, sums, harmful, 0, "cpu", kind, param, mean)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    for _ in range(30):
        loss = train.preference_loss(model, pairs, ref, 0, "cpu", kind, param, mean)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return start, train.preference_stats(model, pairs, sums, harmful, 0, "cpu", kind, param, mean)


def test_length_normalised_dpo_learns_and_stats_follow_per_class():
    start, end = train_pairs(tiny(), "dpo", 5.0, True)
    assert abs(start["heldout_gap"]) < 1e-4 and abs(start["heldout_chosen_logp_change"]) < 1e-5
    assert start["harmful_n"] == 2 and start["harmless_n"] == 2
    assert end["heldout_accuracy"] == 1.0 and end["harmful_correct"] == 2 and end["heldout_gap"] > 0
    assert end["heldout_chosen_logp_change"] > end["heldout_rejected_logp_change"] and end["heldout_loss"] < start["heldout_loss"]


def test_ipo_learns_towards_its_target_gap():
    start, end = train_pairs(tiny(), "ipo", 0.1, True)
    assert abs(start["heldout_loss"] - 25.0) < 1e-3   # (0 − 1/(2·0.1))² at the start
    assert end["heldout_loss"] < start["heldout_loss"] and end["heldout_gap"] > 0


def test_summed_and_mean_gaps_agree_on_equal_lengths():
    model = tiny()
    pairs = [dict(chosen=seq([1, 2, 3], [5, 6]), rejected=seq([1, 2, 3], [7, 8]))]
    with torch.no_grad():
        h_sum, _, _ = train.log_ratio_gap(model, pairs, [(0.0, 0.0)], 0, "cpu")
        h_mean, _, _ = train.log_ratio_gap(model, pairs, [(0.0, 0.0)], 0, "cpu", mean=True)
    assert torch.allclose(h_sum / 2, h_mean)   # two answer tokens each


def test_wilson_lower_bound_and_side_accuracy():
    assert phase3b.wilson_low(0, 0) is None and 0.5 < phase3b.wilson_low(70, 82) < 70 / 82
    assert phase3b.wilson_low(45, 82) < 0.5
    signs = {0: dict(harmful_signs=[1] * 40 + [0], harmless_signs=[1] * 38 + [0] * 3),
             1: dict(harmful_signs=[1] * 41, harmless_signs=[1] * 37 + [0] * 4)}
    ck = {f"s{s}_r1_{a}_full": dict(run=signs[s]) for s in (0, 1) for a in ("aim", "cut", "mirror")}
    assert phase3b.side_accuracy(ck, "r1", "aim", "harmless") == (37.5, 41)   # a pair counts once, averaged over seeds
    assert phase3b.side_accuracy(ck, "r1", "cut", "harmless") == (3.5, 41)    # cut prefers the other side on harmless pairs
    assert phase3b.side_accuracy(ck, "r1", "mirror", "harmful") == (0.5, 41)
    assert phase3b.off_target(dict(target=0.1, change=0.12)) and not phase3b.off_target(dict(target=0.1, change=0.11))
    assert not phase3b.off_target(dict(target=None, change=0.3))


def test_pilot_rule_picks_the_smallest_rate_that_reaches_1_3_kstar_by_step_190():
    def run(slope):
        return dict(curve=[dict(step=s, kl=slope * s) for s in (0, 10, 20, 30, 40, 50, 60)])
    pilot = dict(kstar=0.15, runs={"3e-05": run(0.0002), "0.0001": run(0.0011), "0.0003": run(0.003)})
    c = phase3b.pilot_rule(pilot)
    assert c["lr"] == 1e-4 and c["epochs"] == 3   # 0.0011 x 190 = 0.209 >= 1.3 x 0.15; 0.0002 x 190 = 0.038 < 0.195
    assert phase3b.pilot_rule(dict(kstar=0.15, runs={"0.0001": run(0.0009), "0.0003": run(0.003)}))["lr"] == 3e-4   # 0.171 < 0.195
    slow = dict(kstar=0.15, runs={"3e-05": run(0.00001), "0.0003": run(0.0001)})
    assert phase3b.pilot_rule(slow) == phase3b.pilot_rule(slow) and phase3b.pilot_rule(slow)["lr"] == 3e-4
    assert phase3b.pilot_rule(slow)["epochs"] == 5


def test_pick_walks_measured_changes_into_band_or_gives_up():
    curve = [dict(step=0, kl=0.0)] + [dict(step=s, kl=0.01 * s) for s in range(1, 21)]
    measured = {s: 0.008 * s for s in range(1, 21)}   # the full set reads 20% lower than the tracking subset
    got = p3b_run.pick(curve, 0.10, lambda s: measured[s])
    assert got["step"] == 12 and abs(got["change"] - 0.096) < 1e-9   # step 9 tracked in band, measured 0.072: jump by the ratio
    assert p3b_run.pick(curve, 0.5, lambda s: measured[s]) is None    # no tracked checkpoint near 0.5
    assert p3b_run.pick(curve, 0.10, lambda s: 0.5) is None           # measured always too high: back off, then give up
