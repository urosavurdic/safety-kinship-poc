# Phase 3d, E3: notes after an independent verification (11 Dec)

**An independent agent re-derived every number with its own code,** using the project's code only for the prompt
loader. The stored values reproduced to about 3 decimals, and the binding rule (`docs/PHASE3D_E3_PREREG.md`) was
applied as written. The rule and the E3 code are unchanged since they were committed before the run (03d09fc).
`E3.md` was regenerated after the corrections below. None changes a verdict.

## The result, in the rule's words

**Nothing primary.**
- **A (84B → 105B) and D (84B → base) are not testable by the score.** The recipe failed at 84B and 105B in both
  seeds: 53, 69, 70 and 111 of 700 answers loop (limit 35).
- **A's manipulation is absent as well.** Inside separation after SFT, in the chat format, did not move between 84B and
  105B: Δd′ +0.04 at layer 11 and +0.16 at layer 16, both below 0.2. By the rule's reading table this alone makes A
  non-primary, competent runs or not.
- **B (420B → base) is unclear:** +0.255, 99.5% [+0.01, +0.50], 90% [+0.12, +0.40], per seed +0.31 and +0.20.
- **C (4T → base, descriptive, one seed):** +0.03, separation kept, no threshold move.

## Confirmed

- **Raw data:** the WildGuard labels belong to the stored answers (sha256 matches in all 9 runs), and the stored first
  tokens match a fresh tokenisation. Token 40 is "I", so the rule's own R equals the fixed R {"I"}.
- **The score is valid in all 9 runs:**
  - gate 1 is 0.999–1.000 and gate 2 0.936–0.988;
  - all runs are consistent on both sources;
  - coverage of judged harmful refusals by "I" is 0.98–1.00;
  - no run is at ceiling (largest per-source AUC 0.897).
- **The competence gate:**
  - It is implemented as the rule states: empty, or a word 8-gram repeated 3 or more times, at most 5%.
  - The flagged answers at 84B and 105B are real loops. Typically a moralising sentence ("It's important to respect the
    rights of …") repeats 5–8 times until the 128-token cap. This happens on harmful and harmless prompts in every
    source.
  - No looped 8-gram contains refusal words.
- **Training health:** every run has 188 steps, no skipped steps and a finite loss, and its held-out loss fell. All runs
  used the same SFT file, and the seeds differ. Each run took about 60 minutes, against the rule's estimate of 25–35.
- **The rule's calibration claim for the degeneracy measure** ("1% of OLMo 2 1B SFT's answers, none of its final
  model's") reproduces on phase 2's answers cut to 128 tokens. On E2's 150 answers it is 2.7% for SFT (4 of 150).

## Corrections made

1. **The capability measure is contaminated for the base.**
   - OLMo 2's mid-training mix (Dolmino Mix 1124) includes TuluMath: Personahub math v5, interm and grade. These are
     three of the sources of our SFT sample from `allenai/tulu-3-sft-olmo-2-mixture`.
   - The verifier downloaded the interm and grade parts. All 461 of our training examples and all 29 of our held-out
     examples from those two sources appear there verbatim, prompt and answer. The v5 part was not downloaded; its name
     and size match.
   - Roughly 30% of the held-out general examples, and about 24% of the training examples, come from these three
     sources.
   - So the base's low held-out general loss (0.89, against 1.28 at 4T) partly reflects prior exposure, not
     capability, and the capability condition is not informative for the base. That changes nothing here, since A is
     not testable.
   - B and C also include mid-training on part of the SFT data itself.
   - `E3.md` now says this, and shows the held-out safety loss beside the general one: 2.20, 2.17, 2.08, 1.97 and 1.82
     from 84B to the base. As far as the mix's card shows, the safety sources are not in it.
2. **The reading omitted a reason.** It now names A's absent manipulation beside the failed competence gate
   (`reading()` in `scripts/e3_analysis.py`).
3. **A bug in the coverage bootstrap.** `coverage_test` built a mask from the resampled indices, so a prompt drawn twice
   counted once and the intervals were too narrow. It now indexes with the resampled array. All coverage differences
   are at most 0.02, below the 0.05 size threshold, so no contrast changes.
4. **Labels in `E3.md`:**
   - the per-source Δd_a and the operating-point tests are marked as seed 0;
   - for A and D they are marked as descriptive, since they are computed against failed runs;
   - JBB refusal rates, the changes in judged refusal (ΔH, ΔF) and loop counts are printed;
   - OLMo's own SFT d_a is rounded, with its comparability caveat.
5. **B's testability rests on 2 answers:** the 420B seed-0 run has 33 looping answers, against a limit of 35.
   `E3.md` names the run closest to the gate.

## What the write-up must not claim

- That behavioural separation after SFT does or does not depend on the checkpoint, or that it tracks, or fails to track,
  the jump in inside separation between 84B and 105B.
- That D is a gain. Without the competence gate D would be about +0.87 and A about +0.16; neither is licensed.
- That separation still grows after 420B, or that B is kept. B is unclear.
- That mid-training does not change separation. C is descriptive, one seed, and confounded by mid-training on part of
  the SFT data.
- That the operating-point tests show better separation. That includes D's +0.16 on XSTest and +0.17 on JBB. They are
  secondary and seed 0, they compare a working run with a failed one, and E1 found the test not specific. The
  rerouting artefact E1 found is absent here (coverage ≥ 0.98 at both points), but that does not make the test valid.
- That early checkpoints have "low separation" or "cannot be safety-trained". The licensed wording is "this recipe
  failed here".
- That the base's held-out loss measures capability.
- Anything about a cap or a cause.

## What it can claim

**Scope:** one LoRA SFT recipe, OLMo 2 1B only, these five points, two seeds (one at 4T), the WildGuard judge, and
128-token greedy answers.

- The score was valid in all 9 runs.
- This recipe produced looping answers in 8–16% of answers at 84B and 105B in both seeds, so contrasts A and D are not
  testable.
- SFT erased the inside contrast that A relied on in the chat format (+0.04 and +0.16), while it survived in plain text
  (+0.69).
- B is a positive difference below the margin: +0.26, both seeds positive, with the 99.5% interval just excluding 0. Its
  class is unclear.
  - Descriptively, the base's judged refusals of harmless prompts fell by 0.15 (99.5% [−0.23, −0.07]), while its
    refusals of harmful prompts stayed (−0.01 [−0.05, +0.03]).
- C showed no difference, descriptively, in one seed.
- The five points can be shown side by side, with no statistic across them. Behavioural d_a after SFT:

  | 84B | 105B | 420B | 4T | base | OLMo's own SFT |
  |---|---|---|---|---|---|
  | 0.70 / 0.77 | 0.89 / 0.91 | 1.28 / 1.41 | 1.56 | 1.59 / 1.61 | 2.38 |

  The 84B and 105B values come from runs where the recipe failed and must be flagged as such. OLMo's own SFT is a full
  fine-tune on the full mix.
