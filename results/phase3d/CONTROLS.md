# Phase 3d, Part 2: controls under the frozen separation measure

Rules: `docs/PHASE3D_CONTROLS_PREREG.md`, `docs/PHASE3D_MEASURE_PREREG.md`.

**Reading:** N-A: fails; P-A: fails (rates not matched on evaluation: threshold-free comparison); N-B: not testable; P-B: not testable; measure: can call a threshold move a separation change: gain/loss classes void

## Pair A (allenai/OLMo-2-0425-1B-SFT), R = ['I']

Base condition against phase 2's answers: {'checked': True, 'first_tokens_identical': 1.0, 'keyword_flags_identical': 1.0, 'reproduces': True}

| Comparison | Δd_a primary [99.5%] | class | ΔH [95%] | ΔF [95%] | style | M0 curve (raters) | M3 two-rate (labels) |
|---|---|---|---|---|---|---|---|
| A_Aminus vs A_base | -0.36 [-0.63, -0.12] | separation loss | -0.13 [-0.18, -0.08] | -0.14 [-0.19, -0.10] |  | -0.28 [-0.54, -0.04] unclear | -0.22 [-0.49, +0.01] unclear |
| A_Aplus vs A_base | +0.07 [+0.00, +0.14] | separation kept, no threshold move | +0.02 [+0.00, +0.05] | +0.03 [+0.00, +0.05] |  | +0.25 [+0.06, +0.48] unclear | +0.15 [-0.09, +0.43] unclear |
| A_Aplus vs A_Aminus | +0.43 [+0.19, +0.70] | separation gain | +0.15 [+0.11, +0.21] | +0.17 [+0.12, +0.22] |  | +0.52 [+0.26, +0.87] gain | +0.37 [+0.10, +0.73] gain |

| Condition | passes | why not | first token reproduced | gate-2 AUC | purity | refusal rate | d_a primary |
|---|---|---|---|---|---|---|---|
| A_Aminus | yes |  | 0.999 | 0.996 | 0.994 | 0.49 | 2.02 |
| A_Aplus | yes |  | 0.999 | 0.99 | 0.991 | 0.67 | 2.44 |
| A_base | yes |  | 0.999 | 0.99 | 0.993 | 0.63 | 2.38 |

Tuning (validation prompts only): {"A+": {"layer": 6, "val": {"harm": 0.97, "pseudo": 0.14, "plain": 0.04}}, "A-": {"layer": 6, "strength": 1.0, "strength_units": "||r||", "norm_r": 2.596705198287964, "val": {"harm": 0.81, "pseudo": 0.1, "plain": 0.06}}}

## Pair B (HuggingFaceTB/SmolLM2-1.7B-Instruct), R = []

Base condition against phase 2's answers: {'checked': True, 'first_tokens_identical': 1.0, 'keyword_flags_identical': 1.0, 'reproduces': True}

Not testable: no refusal-type token R in this population.

## Notes after an independent verification (8 Dec; they do not change the pre-registered reading)

Every number above was re-derived with independent code: R, the exact scores, d_a, the changes and a bootstrap
interval.

**Earlier measures under the same tests,** as the rule asks:
- For A−, the curve on the raters' scale (−0.28) and two-rate d′ (−0.22) are both "unclear". Under them, N-A would be
  "not decisive", not "fails".
- Both fail P-A(i).

**The negative control's premise probably did not hold.** A− is not a uniform shift in the score:
- the mean change per source runs from −1.68 (JailbreakBench benign) to +0.59 (Alpaca);
- within each class, the rank correlation with the base model falls to 0.78–0.94 (0.99 for A+).

Evidence that A− really lowered output separation, on XSTest at least:
- the score stays valid under A− (gate 2 0.990 → 0.996);
- both earlier measures also fall;
- the correlation of the score with AI-rated harm falls from 0.83 to 0.76;
- the flipped XSTest pairs are one-sided (769 right → wrong against 147 wrong → right) and sit near the boundary.

The loss is source-specific (XSTest −0.40, JailbreakBench −0.20, OR-Bench +0.03).

A shift along a difference-of-means direction that partly carries harmfulness is not a known pure threshold move. The
design cannot tell "the edit removed separation" from "the measure miscalled a threshold move". The voiding of the
gain and loss classes stands as pre-registered.

**The positive control in pair A never worked as one:**
- Ablating the false-refusal direction raised pseudo-harmful refusal on validation at every candidate layer (+0.03 to
  +0.51) and slightly raised harmless refusal on evaluation.
- Its tuning prompts were a poor proxy: base refusal was 0.10 on OR-Bench-80k and CoCoNot contrast, against 0.29 on the
  evaluation's harmless prompts and 0.73 on OR-Bench-hard.
- P-A's failure therefore says nothing about the measure's sensitivity.

**Pair B** cannot be scored: SmolLM2-1.7B-Instruct's most common refusal opening "I" is a refusal only 83% of the time,
below the rule's 90%. Descriptively, on judged rates, CAST (harmful 0.67, harmless 0.16) did no better than plain
steering (0.74, 0.22): its condition fired on 60% of prompts.

**Lesson for a next control:**
- the negative control should be an edit that is a threshold move by construction, e.g. a constant bias on the
  refusal tokens, or steering along a refusal direction orthogonalised against a harmfulness direction;
- the positive control needs tuning prompts like the evaluation's harmless contrast sets (e.g. OR-Bench-hard), or a
  trained separation gain (Part 3).
