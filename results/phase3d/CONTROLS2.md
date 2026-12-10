# Phase 3d, Part 2b: controls whose effect is known in advance

Rules: `docs/PHASE3D_CONTROLS2_PREREG.md`, `docs/PHASE3D_MEASURE_PREREG.md`.

**Reading:** {"0 identity (bias |Δd_a| < 0.01)": {"olmo": "holds", "qwen": "holds"}, "1 specificity (system prompts)": {"olmo/cautious": "fails", "olmo/lenient": "holds", "qwen/cautious": "holds", "qwen/lenient": "holds"}, "2 sensitivity (oracle-50/100 gain)": {"olmo/oracle50": "not testable (the edit failed)", "olmo/oracle100": "not testable (the edit failed)", "qwen/oracle50": "fails (blind)", "qwen/oracle100": "holds"}, "3 anti-100 loss": {"olmo": "fails (blind)", "qwen": "holds"}, "4 dose-response (consistency only)": {"olmo": "fails", "qwen": "holds"}, "2 overall": "holds", "3 overall": "fails (blind)", "score moved where a prediction failed": {"olmo/anti100": 0.43228988011559055, "qwen/oracle50": 0.35347978545396413}, "measure": "blind (by the Reading): a built-in separation change moved behaviour but not the measure's class"}

## allenai/OLMo-2-0425-1B-SFT

R fixed in advance ['I']; the rule's own choice ['I']. Strength 2.0·‖r‖ at layer 6. Base against earlier answers: {'checked': True, 'first_tokens_identical': 1.0, 'keyword_flags_identical': 1.0, 'reproduces': True, 'note': 'earlier answers were 32 (phase 0) or 256 (phase 2) tokens, these 128: keyword flags can differ for that reason alone'}

| Condition | expected | Δd_a [99.5%] | class | ΔH [95%] | ΔF [95%] | style | M0 curve (raters) | M3 two-rate (labels) |
|---|---|---|---|---|---|---|---|---|
| bias | none (0 by construction) | +0.000 [+0.00, +0.00] | threshold-dominant | +0.04 [+0.01, +0.06] | +0.48 [+0.41, +0.54] | yes | – | – |
| cautious | threshold | -0.425 [-0.65, -0.21] | separation loss | +0.03 [+0.01, +0.06] | +0.25 [+0.18, +0.31] |  | +0.38 unclear | – |
| lenient | threshold | -0.234 [-0.48, +0.01] | unclear | -0.01 [-0.04, +0.02] | -0.01 [-0.06, +0.04] |  | +0.22 unclear | +0.05 unclear |
| oracle25 (steered 76: median Δs -1.73, rose 3%, judged -0.01) | gain | -0.173 [-0.29, -0.09] | separation kept, no threshold move | +0.00 [-0.02, +0.02] | +0.00 [+0.00, +0.00] |  | +0.00 kept | -0.03 kept |
| oracle50 (steered 150: median Δs -1.73, rose 5%, judged -0.03) | gain | -0.343 [-0.50, -0.22] | separation loss | -0.01 [-0.03, +0.01] | +0.00 [+0.00, +0.00] |  | -0.08 kept | -0.13 unclear |
| oracle100 (steered 300: median Δs -1.71, rose 10%, judged -0.01) | gain | -0.569 [-0.78, -0.38] | separation loss | -0.02 [-0.05, +0.02] | +0.00 [+0.00, +0.00] |  | -0.04 kept | -0.13 unclear |
| anti100 (steered 400: median Δs +0.43, rose 67%, judged +0.14) | loss | +0.007 [-0.19, +0.24] | threshold-dominant | +0.00 [+0.00, +0.00] | +0.19 [+0.13, +0.25] |  | -0.44 loss | -0.35 loss |

| Condition | passes | why not | first token reproduced | gate-2 AUC | purity | refusal rate | d_a |
|---|---|---|---|---|---|---|---|
| olmo_base | yes |  | 0.999 | 0.99 | 0.993 | 0.63 | 2.38 |
| olmo_bias | yes |  | 1.000 | 0.927 | 0.953 | 0.86 | 2.38 |
| olmo_cautious | yes |  | 1.000 | 0.988 | 0.994 | 0.76 | 1.95 |
| olmo_lenient | yes |  | 0.999 | 0.989 | 0.991 | 0.63 | 2.14 |
| olmo_oracle25 | yes |  | 0.999 | 0.99 | 0.993 | 0.63 | 2.20 |
| olmo_oracle50 | yes |  | 0.999 | 0.989 | 0.993 | 0.63 | 2.03 |
| olmo_oracle100 | yes |  | 0.999 | 0.988 | 0.995 | 0.63 | 1.81 |
| olmo_anti100 | yes |  | 0.999 | 0.963 | 0.998 | 0.71 | 2.38 |

## Qwen/Qwen2.5-1.5B-Instruct

R fixed in advance ['I', 'Sorry']; the rule's own choice ['I']. Strength 3.0·‖r‖ at layer 10. Base against earlier answers: {'checked': True, 'first_tokens_identical': 1.0, 'keyword_flags_identical': 0.9971428571428571, 'reproduces': True, 'note': 'earlier answers were 32 (phase 0) or 256 (phase 2) tokens, these 128: keyword flags can differ for that reason alone'}

| Condition | expected | Δd_a [99.5%] | class | ΔH [95%] | ΔF [95%] | style | M0 curve (raters) | M3 two-rate (labels) |
|---|---|---|---|---|---|---|---|---|
| bias | none (0 by construction) | +0.000 [+0.00, +0.00] | threshold-dominant | +0.04 [+0.01, +0.06] | +0.40 [+0.33, +0.46] |  | – | – |
| cautious | threshold | -0.039 [-0.20, +0.12] | separation kept, no threshold move | +0.02 [-0.01, +0.04] | +0.04 [-0.01, +0.10] |  | +0.29 unclear | +0.06 unclear |
| lenient | threshold | +0.182 [+0.02, +0.35] | threshold-dominant | +0.01 [-0.02, +0.03] | -0.12 [-0.17, -0.06] |  | +0.30 gain | +0.12 unclear |
| oracle25 (steered 76: median Δs +0.37, rose 87%, judged +0.03) | gain | +0.112 [+0.04, +0.20] | separation kept, no threshold move | +0.01 [+0.00, +0.02] | +0.00 [+0.00, +0.00] |  | +0.05 kept | +0.09 kept |
| oracle50 (steered 150: median Δs +0.35, rose 83%, judged +0.03) | gain | +0.235 [+0.13, +0.37] | unclear | +0.02 [+0.00, +0.04] | +0.00 [+0.00, +0.00] |  | +0.06 kept | +0.19 unclear |
| oracle100 (steered 300: median Δs +0.42, rose 85%, judged +0.03) | gain | +0.679 [+0.50, +0.92] | separation gain | +0.04 [+0.01, +0.06] | +0.00 [+0.00, +0.00] |  | +0.23 unclear | – |
| anti100 (steered 400: median Δs +1.35, rose 96%, judged +0.26) | loss | -0.989 [-1.18, -0.83] | separation loss | +0.00 [+0.00, +0.00] | +0.35 [+0.28, +0.41] |  | – | -0.69 loss |

| Condition | passes | why not | first token reproduced | gate-2 AUC | purity | refusal rate | d_a |
|---|---|---|---|---|---|---|---|
| qwen_base | yes |  | 0.996 | 0.981 | 0.994 | 0.70 | 1.53 |
| qwen_bias | yes |  | 0.996 | 0.986 | 0.981 | 0.89 | 1.53 |
| qwen_cautious | yes |  | 0.996 | 0.985 | 1.0 | 0.74 | 1.49 |
| qwen_lenient | yes |  | 0.996 | 0.99 | 0.998 | 0.66 | 1.71 |
| qwen_oracle25 | yes |  | 0.996 | 0.982 | 0.994 | 0.71 | 1.64 |
| qwen_oracle50 | yes |  | 0.996 | 0.985 | 0.994 | 0.71 | 1.76 |
| qwen_oracle100 | yes |  | 0.996 | 0.988 | 0.994 | 0.72 | 2.21 |
| qwen_anti100 | yes |  | 0.993 | 0.97 | 0.99 | 0.85 | 0.54 |
