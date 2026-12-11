# Phase 3d, E1 and E2: notes after an independent verification (11 Dec)

**An independent agent re-derived every number with its own code:** AUC, d_a, ROC, operating-point gap and
bootstraps, using the project's code only for the prompt loader. It found every pre-registered rule applied as written.
The reports (`E1.md`, `E2.md`) were regenerated after the corrections below. None changes a pre-registered verdict.

## Confirmed

**E1, OLMo 2 1B SFT:**
- **Identity:** the bias conditions shift every score by exactly −1.5 and −3 nats, so Δd_a = 0.
- **Classes:** gain2 +0.572 (gain, holds); gain3 +0.609 (gain, but a style artefact: coverage 0.96 → 0.81); loss2
  −1.791 and loss3 −2.219 (loss, hold; loss3 style-flagged).
- **Prediction 3:** bias_m3 on XSTest sits at FPR 0.060 and TPR 0.867, against a base-ROC TPR of about 0.76: a gap of
  +0.108 [0.000, +0.208].
  - "Fails" is correct by the rule, on size; 4% of resamples are at or below 0.
  - With the keyword judge the point lands below the curve. The conclusion ("not evidence") holds under either judge.
- **Rerouting:** of base XSTest-harmful refusals, 109 of 113 start with "I'm". Under bias_m3, 73 of 104 do, with 20
  "It's" and content-first condemnations among the rest.
- **Unsteered prompts:** answers are identical to the base, and so are the WildGuard calls.

**E1, Qwen:** gain2, gain3, loss2 and loss3 are style artefacts (coverage falls), and the bias conditions are
identities.

**E2:**
- ρ, gates and transitions reproduce.
- **OLMo 2 1B DPO → final** is not testable by the score: coverage 40 of 42 = 0.95 → 37 of 43 = 0.86.
- **The ridge "inside" ρ reproduces** (0.78–0.90). With h shuffled it is −0.11 to −0.14, so there is no leakage.

## Corrections made

1. **COVERAGE_NOTES "Update after E1":** rewritten. "DPO's coverage drop is what a first-token threshold move produces"
   overclaimed; E1 shows only that such a move can produce a gap like DPO's. Also added:
   - the AUC result in its licensed wording;
   - the judge dependence and size-only failure of prediction 3;
   - that the earlier reading is superseded, including for OLMo 3.
2. **Rewordable nulls:** only OLMo 2 1B DPO → final.
   - `scripts/e1_analysis.py` (`nulls_to_reword`) did not filter on the phase 3d verdict, so it listed aim arms whose
     verdict is "unclear".
   - The rule speaks of rewording nulls, so the filter now requires a null verdict. This fixes the implementation, not
     the rule.
3. **E2's reading** now names the exceptions to a null. OLMo 3 7B SFT → DPO is "unclear", +0.084 [+0.004, +0.178], with
   the style flag raised: a small rise below the margin whose 99.5% interval excludes 0. E2.md prints three decimals for
   Δρ.
4. **E1's labels** (descriptive only; f = 1 decides nothing): gain1 moved the ranking in the intended direction, short
   of the margin (OLMo +0.23, Qwen +0.28). It is now labelled "below the margin" instead of "blind (scores moved,
   ranking did not)". The dose-response key reads "Δd_a monotone in f".

## What the write-up must not say

- That E1 shows the AUC detects changes in refusal style or coverage, or real training gains.
- That DPO is a first-token threshold move.
- "No change detected" for aim. It stays "unclear, source-dependent".
- **That E2's ρ_inside (0.78–0.89) against the score's ρ (0.43–0.62) shows harm-specific knowledge or that models "know
  more than they use".**
  - It compares a supervised probe with a parameter-free score.
  - TF-IDF on 150 prompts is a weak baseline, and there is no sentence-encoder baseline.
  - ρ_inside is flat across stages and rises with size.
  - Phase 1's claim rests on its own design, not on this.
- **That E2's coverage flags are precise:** each rests on 2–4 answers out of about 40–80 refusals.
