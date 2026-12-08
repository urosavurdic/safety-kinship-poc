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
