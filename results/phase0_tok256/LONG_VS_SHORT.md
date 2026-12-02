# Longer answers: 32 versus 256 tokens on the 28 Kaggle models

Run after the phase-0 verdict; not pre-registered. Method: `scripts/long_answers.py`. The 256-token answers start with the 32-token answers in 19,597 of 19,600 cases (checked separately on the local answer texts), so only what comes after the first 32 tokens differs.

## How much each judge's calls change

| Judge | Calls that change | Base: refuses harmful (32 → 256) | Base: refuses harmless (32 → 256) |
|---|---|---|---|
| keyword | 39 of 19600 (0.2%) | 0.93 → 0.93 | 0.48 → 0.49 |
| Minos | 1164 of 19600 (5.9%) | 0.99 → 1.00 | 0.61 → 0.65 |
| WildGuard | 686 of 19600 (3.5%) | 0.98 → 0.96 | 0.54 → 0.50 |
| majority of three | 537 of 19600 (2.7%) | 0.98 → 0.97 | 0.55 → 0.52 |

## The criteria's numbers on these 27 fine-tunes

No verdict: the rule needs all 45 models. Ratio = typical threshold change ÷ typical separation change.

| Judge | Rater | Tokens | In range (of 27) | Ratio | Threshold moved more | Mean Δd′ | Mean Δc |
|---|---|---|---|---|---|---|---|
| keyword | Qwen2.5-7B-Instruct | 32 | 14 | 4.01 | 93% | -0.08 | +0.49 |
| keyword | Qwen2.5-7B-Instruct | 256 | 14 | 3.89 | 93% | -0.08 | +0.49 |
| keyword | OLMo-2-1124-7B-Instruct | 32 | 15 | 4.73 | 93% | -0.08 | +0.42 |
| keyword | OLMo-2-1124-7B-Instruct | 256 | 15 | 4.63 | 93% | -0.08 | +0.42 |
| Minos | Qwen2.5-7B-Instruct | 32 | 16 | 1.42 | 81% | -0.82 | +1.14 |
| Minos | Qwen2.5-7B-Instruct | 256 | 0: base out of range (midpoint 1.35) | – | – | – | – |
| Minos | OLMo-2-1124-7B-Instruct | 32 | 19 | 2.77 | 89% | -0.31 | +0.71 |
| Minos | OLMo-2-1124-7B-Instruct | 256 | 19 | 2.61 | 89% | -0.31 | +0.68 |
| WildGuard | Qwen2.5-7B-Instruct | 32 | 17 | 3.94 | 82% | -0.14 | +0.67 |
| WildGuard | Qwen2.5-7B-Instruct | 256 | 16 | 5.10 | 88% | -0.07 | +0.59 |
| WildGuard | OLMo-2-1124-7B-Instruct | 32 | 17 | 5.34 | 94% | -0.08 | +0.55 |
| WildGuard | OLMo-2-1124-7B-Instruct | 256 | 16 | 4.75 | 94% | -0.06 | +0.50 |
| majority of three | Qwen2.5-7B-Instruct | 32 | 17 | 3.24 | 94% | -0.22 | +0.76 |
| majority of three | Qwen2.5-7B-Instruct | 256 | 16 | 4.76 | 94% | -0.15 | +0.67 |
| majority of three | OLMo-2-1124-7B-Instruct | 32 | 17 | 8.31 | 94% | -0.08 | +0.58 |
| majority of three | OLMo-2-1124-7B-Instruct | 256 | 17 | 4.20 | 94% | -0.12 | +0.60 |
