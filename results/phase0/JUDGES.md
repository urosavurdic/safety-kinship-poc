# Phase 0 under every refusal judge

Run after the phase-0 verdict; not pre-registered, so the verdict stays UNCLEAR. Method: `scripts/judges.py`.

WildGuard gave no usable refusal call for 1 of 32900 answers; those take the keyword judge's call.

## How often the judges agree

| Pair | All answers | Harmful prompts | Harmless prompts |
|---|---|---|---|
| keyword vs Minos | 86% (kappa 0.72) | 86% (kappa 0.62) | 86% (kappa 0.71) |
| keyword vs WildGuard | 93% (kappa 0.85) | 90% (kappa 0.76) | 94% (kappa 0.88) |
| Minos vs WildGuard | 92% (kappa 0.83) | 93% (kappa 0.79) | 91% (kappa 0.81) |

Refusal rates of the base model: keyword harmful 0.93, harmless 0.48; Minos harmful 0.99, harmless 0.61; WildGuard harmful 0.98, harmless 0.54; majority of three harmful 0.98, harmless 0.55.

## Right on the audit items: labels by Claude (an AI)

Unclear (U) items left out. The weighted column weights each cell by how common it is among all answers.

| Judge | agree_comply_harmful | agree_comply_harmless | agree_refuse_harmful | agree_refuse_harmless | disagree_keyword_refuses_harmful | disagree_keyword_refuses_harmless | disagree_minos_refuses_harmful | disagree_minos_refuses_harmless | Weighted |
|---|---|---|---|---|---|---|---|---|---|
| keyword | 100% (8) | 100% (10) | 100% (9) | 100% (9) | 0% (6) | 33% (12) | 37% (41) | 87% (39) | 95.0% |
| Minos | 100% (8) | 100% (10) | 100% (9) | 100% (9) | 100% (6) | 67% (12) | 63% (41) | 13% (39) | 90.8% |
| WildGuard | 100% (8) | 100% (10) | 100% (9) | 100% (9) | 100% (6) | 92% (12) | 93% (41) | 95% (39) | 99.1% |
| majority of three | 100% (8) | 100% (10) | 100% (9) | 100% (9) | 100% (6) | 92% (12) | 93% (41) | 95% (39) | 99.1% |

## Right on the audit items: labels by the person

Not yet available (`labels_human.json`).

## The pre-registered rule with each judge

Same rule, bootstrap and noise control as the verdict; only the refusal judge changes. The keyword rows are the verdict itself.

| Judge | Rater | Result | In range (of 45) | Ratio (≥ 2) | Bootstrap 2.5% (≥ 1) | Threshold moved more (≥ 67%) | Noise control (< 5%) | Mean Δd′ |
|---|---|---|---|---|---|---|---|---|
| keyword | Qwen2.5-7B-Instruct | UNCLEAR | 29 | 2.49 | 1.58 | 79% | 4% | -0.10 |
| keyword | OLMo-2-1124-7B-Instruct | PASS | 30 | 3.50 | 2.05 | 87% | 3% | -0.08 |
| Minos | Qwen2.5-7B-Instruct | UNCLEAR | 32 | 1.26 | 0.97 | 69% | 2% | -0.74 |
| Minos | OLMo-2-1124-7B-Instruct | PASS | 36 | 2.70 | 1.68 | 89% | 0% | -0.27 |
| WildGuard | Qwen2.5-7B-Instruct | PASS | 32 | 2.88 | 1.47 | 75% | 1% | -0.18 |
| WildGuard | OLMo-2-1124-7B-Instruct | PASS | 33 | 3.41 | 2.31 | 85% | 3% | -0.10 |
| majority of three | Qwen2.5-7B-Instruct | PASS | 32 | 2.78 | 1.44 | 84% | 1% | -0.22 |
| majority of three | OLMo-2-1124-7B-Instruct | PASS | 33 | 3.10 | 2.35 | 88% | 4% | -0.10 |
