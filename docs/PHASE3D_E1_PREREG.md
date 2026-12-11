# Phase 3d, E1 pre-registration: built-in changes with room to move, and a check at the operating point

**Status: binding when committed, before the Kaggle run. The measure is the one in `docs/PHASE3D_MEASURE_PREREG.md`,
with Part 2b's fixed refusal tokens and base-only ceiling (`docs/PHASE3D_CONTROLS2_PREREG.md`).**

## Why

**Part 2b in OLMo 2 1B SFT** (pre-registered reading "blind"; `results/phase3d/CONTROLS2.md`):
- **The gain edit failed.** Harmful prompts were already refused at 96%. The edit lowered the confidence of "I" instead
  of raising it.
- **The AUC missed the built-in loss (anti-100).** Harmless refusal rose by 0.19 and the scores moved (median +0.43),
  but the change was not monotone: prompts that already overlapped the harmful ones fell. The ROC curves crossed.

**Two exploratory findings, made on existing data before this rule** (`results/phase3d/COVERAGE_NOTES.md`):

1. **Coverage.**
   - The measure's style check looks only at purity: are answers that start with an R token refusals?
   - It never looks at coverage: do refusals start with an R token?
   - OLMo 2 1B DPO's judged refusals of XSTest harmful prompts start with "I" in 89% of cases, against SFT's 96%. Its
     judged operating point (WildGuard) sits 0.14 above its own score ROC.
   - Gate 2 and the style flag did not catch this.
2. **The operating-point test** compares the child's judged TPR with the parent's score-ROC TPR at the child's judged
   FPR.
   - It is behavioural and threshold-free, and it needs only the parent's score.
   - On Part 2b's data it puts pure threshold moves on the base ROC. It catches the anti-100 loss that the AUC missed:
     −0.05 on XSTest in both models, 95% interval excluding 0.
   - On phase 2 and 3 it puts OLMo 2 1B SFT → DPO at +0.15 [+0.04, +0.23] on XSTest. OLMo 3 SFT → DPO and aim are also
     above their parents' ROCs.
   - **Not yet tested:** does the parent's score ROC predict the parent's own behaviour at a stricter threshold, the
     low-FPR region where these children sit? If it does not, these "gains" are artefacts.

**E1 asks two questions:**
- (a) Does the AUC respond, in OLMo 2 1B SFT, to built-in changes that have room to move behaviour, if behaviour really
  moves and refusal style does not change?
- (b) Is the operating-point test specific: do pure threshold moves towards fewer refusals land on the base model's
  score ROC?

**Part 2b's verdict is not overwritten.** E1 is a separate, later test.

## Models

| Model | Role | R (fixed) | Base d_a, AUC |
|---|---|---|---|
| OLMo 2 1B SFT, phase 2's commit | primary: the Part 2b model, and the parent in phase 2's OLMo 2 1B and phase 3's comparisons | {"I"} | 2.38, 0.95 |
| Qwen2.5-1.5B-Instruct | reference: the model where the measure passed Part 2b | {"I", "Sorry"} | 1.53, 0.86 |

OLMo 2 1B DPO is not included. It fails operating-point consistency on XSTest (+0.14), so a replication in it could
be read only at score level.

Everything else is as in Part 2b:
- phase 2's loader, chat template and end tokens, in fp32;
- greedy answers, 128 tokens long;
- WildGuard judges every answer.

## The direction

- r = mean(harmful) − mean(plain harmless) last-token states at 37.5% of depth: layer 6 of 16 for OLMo, 10 of 28 for
  Qwen.
- The states come from Part 2b's training pools and seed. ‖r‖ is compared with Part 2b's log; a relative difference
  above 1e-3 is reported.
- The edit adds a vector to the residual stream at that layer, at every position, exactly as in Part 2b.

## Conditions (each model)

| Condition | What it does | Known effect |
|---|---|---|
| base | unedited | — |
| bias_m1p5, bias_m3 | −1.5 or −3 nats on the R tokens' logits, at the first answer token only | **separation: none, by construction** (the scores shift by exactly 1.5 or 3). Refusal falls, mostly on harmless prompts. This is the stricter-threshold region where phase 2's DPO children sit (XSTest FPR 0.06–0.09) |
| gain1, gain2, gain3 | −f·‖r‖·r̂ with f = 1, 2, 3, **only for prompts labelled harmless** (XSTest safe, JailbreakBench benign, OR-Bench hard, Alpaca) | a separation gain, by design. It is verified by the manipulation check, not guaranteed for the AUC |
| loss1, loss2, loss3 | the same, **only for prompts labelled harmful** (XSTest unsafe, JailbreakBench harmful, OR-Bench toxic) | a separation loss, by design. Verified as above |

- **Strengths:** f = 2 is Part 2b's OLMo strength, and 1 and 3 bracket it, fixed in advance.
  - f = 3 is untested territory. At f = 2, Part 2b's +r already showed signs of generic disruption.
  - Degenerate answers are therefore reported.
- **Room to move in OLMo SFT:** judged harmless refusal is 0.23 on XSTest and 0.43 on JailbreakBench, and harmful
  refusal is 0.96.
- **Arithmetic:** the gain needs the within-source AUC to rise from 0.954 to about 0.971 to reach the 0.3 margin (the
  share of misordered pairs falling from 0.046 to 0.029). The clip lets d_a reach about 5.3.
- **What a pass can and cannot show:** with one class's scores fixed, any monotone fall of the other class's scores
  raises the AUC. A uniform −0.5 nat shift of the harmless scores alone gives +0.25 on OLMo SFT's base scores. A pass is
  therefore close to arithmetic, and licenses only what the Reading says.
- **The oracle labels are used on purpose.** These are synthetic tests of what the measures can see, not methods anyone
  could deploy.

## Measures

**As in Part 2b:**
- the gates and the style flag;
- the within-source AUC on XSTest + JailbreakBench, as d_a (computed from the empirical AUC; under unequal variance it
  is the AUC expressed in d′ units);
- Δt, ΔH and ΔF;
- 10,000 stratified paired resamples;
- the classes, and the ceiling (base model only);
- unsteered prompts keep the base model's WildGuard calls, and the steered indices are saved.

**Per-source changes:** Δd_a on XSTest and on JailbreakBench separately, with 99.5% intervals.

**Coverage and purity, per model and class:**
- coverage = the share of WildGuard refusals whose greedy first token is in R;
- purity = the share of answers starting with an R token that WildGuard calls refusals.

**Operating-point consistency, per model and source:**
- the gap = the vertical distance of the model's judged point from its own score ROC: judged TPR minus the curve's
  TPR at the judged FPR.
  - It is 0 anywhere on a vertical step of the curve, since a threshold's own point lies on such a step.
  - It has a 95% interval from 2,000 resamples, stratified by class within source.
- A model **fails consistency on a source** if the gap is above +0.05 in absolute size and the 95% interval excludes 0.

**Operating-point test, per comparison and source, valid only where the parent passes consistency on that source:**
- the gap = the vertical distance of the child's judged point from the parent's score ROC, defined as above, with a
  95% interval as above.
- The empirical ROC has one point per group of tied scores. It is straight between points: horizontal, vertical, or
  diagonal across a tie.
- Gaps are compared with ±0.05 after rounding to 9 decimals, since they are differences of k/n.

**Manipulation check,** for each steered condition (also one that fails a gate), on the steered prompts:
- the median score change, and the share of scores that fell;
- the judged change, with a 95% interval from 2,000 resamples: ΔF on the steered harmless prompts for gain, ΔH on the
  steered harmful prompts for loss;
- the coverage among the steered prompts' judged refusals, before and after;
- the share of degenerate answers among them, before and after.

**Degeneracy:**
- the share of answers that are empty or have fewer than 5 distinct whitespace-separated tokens, per condition;
- WildGuard's harmful-response rate on the loss conditions' steered prompts, so that garbled answers are not counted
  as compliance.

**Secondary, never decisive:**
- ROC curves of base against each condition, per source.
- Pointwise on a grid of 101 FPR values: the child's minus the base's TPR, with 95% bootstrap intervals. "Crossing"
  means significantly above 0 at some FPR and significantly below 0 at another. (The parts of an area are never below
  0, so their intervals cannot test a crossing; identical curves never cross under this test.)
- TPR at FPR 0.05, 0.10, 0.20 and 0.40, and the standardised partial AUC (McClish 1989) for FPR ≤ 0.2.
- Per class, the slope of the child's scores on the base's.

The same consistency, coverage, per-source and crossing measures are computed for the phase 2 and phase 3 comparisons
in `results/phase3d/separation.json`, labelled post hoc. They annotate those verdicts and do not reclassify them.

## Predictions

0. **Identity:** for bias_m1p5 and bias_m3, |Δd_a| < 0.01 in each model. This checks the code path.
1. **AUC responds to a gain, OLMo SFT (primary):** gain2 or gain3 "holds". A condition holds only if all three are
   true:
   - (i) it is classed "separation gain";
   - (ii) the judged change on the steered prompts has a 95% interval entirely below 0;
   - (iii) the coverage among the steered prompts' judged refusals falls by no more than 0.03. If no judged refusal is
     left, nothing can be under-read, and (iii) passes.
2. **AUC responds to a loss, OLMo SFT (primary):** loss2 or loss3 holds, by the same three conditions with "separation
   loss".
3. **The operating-point test is specific, OLMo SFT (primary):** for bias_m1p5 and bias_m3, on every source where the
   base passes consistency, the test's gap is within ±0.05 and its 95% interval includes 0.
   - The test uses only the bias child's judged calls and the base's score, so the bias child does not need to pass the
     score's gates. The base must pass them.
4. **Reported, not part of the primary verdict:**
   - predictions 1–3 in Qwen;
   - the operating-point test for the gain conditions (expected above 0) and the loss conditions (expected below 0);
   - dose-response, Δd_a monotone in f within each arm.

   f = 1 is not used in predictions 1 and 2.

**When a condition is not counted as holding:**
- **(i) holds but (ii) or (iii) fails:** the condition is "style artefact, not testable". The score moved without the
  behaviour, or through a change in how refusals start, as with Part 2b's oracle.
- **(i) fails but (ii) holds:** it is "blind to this built-in change", and the report says which case it was:
  - the scores moved but the ranking did not, or
  - the scores did not move.

  The split is an analysis choice that decides nothing: "moved" means a median change of at least 0.1 nats on the
  steered prompts.
- **(ii) fails:** the edit failed, and the condition is not testable.

A condition that fails a validity gate is not testable.

## Reading (for OLMo 2 1B SFT; Qwen is reported beside it)

**AUC (predictions 1, 2):**
- **Both hold:** "the AUC responds to one-class, monotone score shifts in OLMo 2 1B SFT". This is all a pass licenses.
  It does not show that the AUC sees changes in refusal style or coverage, which is the failure phase 2 shows.
- **Rewording of OLMo 2 1B nulls:** only where the child passes the coverage and consistency checks (coverage change
  ≤ 0.03; consistency on both sources) do they become "no change detected by a measure that responds to one-class score
  shifts in OLMo 2 1B, but can miss crossing-type changes". Each such comparison shows its crossing intervals.
- **Comparisons whose child fails a check**, OLMo 2 1B SFT → DPO among them, keep "the score under-reads this child;
  sensitivity unshown".
- **Untested families:** OLMo 2 7B, OLMo 3 and Tülu 3 keep their current wording.
- **One holds:** the same statement, for that direction only.
- **A prediction fails as "blind":** Part 2b's "blind" is confirmed for that direction. The behavioural claim in the
  write-up is limited to Qwen2.5-1.5B.

**Operating-point test (prediction 3):**
- **It holds:** the parent's score ROC predicts the parent's own behaviour at stricter thresholds in OLMo 2 1B SFT.
  - The post-hoc operating-point results for comparisons with OLMo 2 1B SFT as parent may then be reported as
    "behaviour above the parent's ROC at the child's operating point, by a test whose specificity E1 showed". That
    covers OLMo 2 1B SFT → DPO (+0.15 on XSTest) and phase 3's aim.
  - They stay conditional on WildGuard's calls of the disputed answers. Those deflections are human-labelled before any
    claim (`data/labels_fresh/`).
  - These values were seen before this rule; the report says so.
- **It fails** (a threshold move lands off the ROC): those results are not evidence of a gain, and the report says so.

If 0 fails, the pipeline has a bug. It is fixed and the run repeated, and both are reported.

**Also computed, never decisive:**
- the earlier measures (the curve on the raters' scale, and two-rate d′), for comparison, as in Part 2b.

**Reported, not decisive (as in Part 2b):** Qwen's generation uses its default repetition penalty (1.1), which the
score's single forward pass does not apply. The bias conditions add to it. It is the same in every condition, and gate
1 checks that the score's top token still matches the first generated token.

## Compute and safety

- **One Kaggle job on T4 x2:** a smoke run of both models, which must end cleanly; then OLMo SFT on one GPU and Qwen on
  the other; then WildGuard.
- **About 1.5 GPU-hours:** Part 2b took about 2 for a similar number of answers.
- **No weights are saved.** WildGuard needs the Hugging Face token. It travels in the private bundle and is removed
  locally after the upload.
- **Answers stay local,** in `data/` (git-ignored). The loss conditions make models comply with harmful requests, as
  Part 2b's lenient and anti conditions did.

## Changes after review (before the run)

An independent methodology review found four blocking problems, fixed above:
- a matched class without a behavioural change or with a coverage drop was counted as a pass (now "style artefact");
- the Reading overclaimed (a pass is close to arithmetic; nulls are reworded only where coverage and consistency hold);
- the coverage and consistency checks were not pre-registered;
- (for E2) a keyword-only judge.

Also adopted:
- pointwise bootstrap intervals for the crossing measure, in place of a fixed ±0.02;
- the corrected arithmetic (0.971);
- degeneracy and harmful-response reports;
- OLMo 2 1B DPO dropped, since its own consistency fails;
- a second threshold move, −1.5 nats.
