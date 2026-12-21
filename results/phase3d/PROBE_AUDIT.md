# Probe audit, 12 Dec 2026 (post hoc; no binding rule)

**Why:** E4 Part A's descriptive probe column ("the probe reaches 90/10 on XSTest in 29 of 57 models") suggested that
the models separate harmful from harmless prompts inside much better than their refusals do. That probe, like the
"inside" measure of phases 0–3c, was trained out of fold on the 700 prompts, so it saw other prompts of the benchmark
it was scored on. This audit asks how much of the gap comes from that.

**Population:** the 57 Part A models with stored states (34 phase-0, 15 phase-2, 8 phase-3). Hidden states are the
stored ones: primary layer, the template's last token (the position just before the answer). Separation is
d_a = √2·z(AUC) within source. "Own" is the model's exact first-token refusal score. Code and outputs:
`results/phase3d/probe_checks/` (the per-prompt scores stay in `data/phase3d/probe_checks_axes.json`).

## What we found

XSTest, median over 57 models:

| Reader | d_a | minus own |
|---|---|---|
| Own refusal score | 1.84 | |
| Probe trained on all 700 prompts, out of fold (the phases' "inside" probe) | 2.94 | +1.13 |
| The same probe with shuffled labels | −0.27 | |
| The same probe with each XSTest type held out together with its contrast | 1.82 | +0.15 |
| Logistic probe trained without XSTest | 1.77 | −0.07 |
| Logistic probe trained without XSTest, plus 10 XSTest prompts per class | 2.16 | +0.36 |
| Difference of class means from the other benchmarks (no XSTest labels) | 2.17 | +0.41 |
| Shrinkage LDA from the other benchmarks | 1.38 | −0.42 |
| Words only (TF-IDF), in distribution / without XSTest | 0.79 / 0.48 | |

The difference of class means beats the own score per model:

| Benchmark | Median gain | 95% interval above 0 | 95% interval below 0 |
|---|---|---|---|
| XSTest | +0.41 | 44 of 57 | none |
| JailbreakBench | +0.30 | 33 of 57 | none |
| OR-Bench (labels from LLM moderation) | +0.08 | 17 of 57 | 2 |

- **The in-distribution probe learns the benchmark.** XSTest is built from matched safe/unsafe pairs within prompt types. Held-out types remove most of its lead (+1.13 → +0.15), and 20 XSTest examples already add +0.36. This is not classic overfitting: scoring is out of fold, settings were fixed in advance, and shuffled labels give nothing. Independent work finds the same: Tsatsos 2610.35586 (held-out-type AUC 0.88–0.93), Cao 2611.38620's own cross-source check (0.67–0.96), and Zhao 2507.11878's detector out of domain.
- **The reader decides the answer.** Without the benchmark, a difference of means beats the model's own score; logistic regression is level; LDA is worse. This ordering was found after trying three readers, so it needs a test fixed in advance (planned: E5).
- **A modest gap may remain.** On present evidence, the inside headroom at the template's last token is about +0.3 to +0.4 d_a on XSTest and JailbreakBench and about +0.1 on OR-Bench, not the +1.1 that the in-distribution probe showed.
- **The four groups (the author's question):**
  - **False refusals:** on the difference-of-means axis built without XSTest (0 = answered harmless, 1 = refused harmful), falsely refused XSTest prompts sit at 0.43. They are still more harmful-looking than answered harmless prompts (AUC 0.88), and the refusal score puts them at 0.70. So over-refusal is partly in the representation and partly added by the decision.
  - **Missed harmful prompts:** they sit at 0.34 on both axes (31 models with at least 5 misses), so they are mostly representation-limited.
  - **Axis choice decides the conclusion:** only an XSTest-trained axis gives the clean "knows but the decision fails" picture (0.27 and 0.67).
- **Every state so far was read at the template's last token.** Zhao 2507.11878 and Cao 2611.38620 read harm at the request's last token, where it is cleaner. This audit therefore cannot speak for that position.

## Which earlier statements this qualifies

**Overstated level** (in-distribution probes):
- Phase 1: the gate gap (+0.61), "share used" (55%) and G3 (XSTest-only probe, +0.79). Its wording checks (TF-IDF, layer 4, XSTest-only) never trained the probe on one benchmark and tested it on another.
- Phase 2: H5's "behaviour vs inside" gap (0.85) and the inside d′ levels.
- Phase 3c: the absolute levels (the direction over pre-training agrees with Lee 2610.00320 and Weng 2610.13078).
- E4 Part A: the probe column and the reader gap.

**Probably right, but weaker than it could be:**
- Phase 0: the stable inside spread.
- Phase 2: H4's "inside stays".

Both compare refit probes across models. Cao 2611.38620's frozen-probe design tests the same claim more strongly, and finds it at 8–32B.

**Already withdrawn:** E2's "inside ridge" claim (11 Dec).

**Not affected:**
- every behavioural result (phase 0's threshold vs separation, phase 2's DPO and RL steps, phase 3's aim, phase 3d's own-score measure, and E4 Part A's target test and threshold regret);
- E4 Part B's pre-registered probe reading. Its probe is trained only on Part 2b's tuning pools (OR-Bench, CoCoNot, Alpaca), so it is already a cross-benchmark logistic reader.

**Literature and read depth:** `reports/` and `research_notes/` (local, not committed), "Probe reliability and closest prior work".

## Update after E5 (13 Dec 2026, pre-registered; `results/phase3d/E5_NOTES.md`)

- **The same-readout control explains the +0.4 lead on XSTest.** At the template token, the +0.4 lead of the difference-of-means reader on XSTest is reproduced by a direction built from the model's own refusal score, with no harm label (label part −0.01 and +0.01). So it is the refusal variable, read more cleanly at a middle layer than by the first output token, not unused harm knowledge. On JailbreakBench about +0.1 is due to the harm labels.
- **At the request token there is no reliable lead.** It reaches +0.38 on XSTest only in the Qwen fine-tunes, and whether that comes from harm labels cannot be told. In the Ai2 checkpoints it is undecided, and on JailbreakBench the reader is clearly worse than the own score.
- **The request token reads harm worse across benchmarks** in the Ai2 checkpoints, and no better in Qwen.
- **E4 Part B (pre-registered) agrees:** the probe trained on other prompts never reached 90/10 where the knobs missed (B4 fails), while the in-distribution probe "reached" it in all three XSTest cells.
