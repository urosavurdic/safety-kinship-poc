# Phase 0: checks after the verdict

Not pre-registered; run after the verdict was seen. They help read the verdict and do not change it.

## 1. Does the separation change follow the threshold change?

Spearman correlation of Δd′ with Δc over the in-range fine-tunes, and the mean Δd′ (negative = loses separation).

| Judge | Rater | In range | Spearman(Δd′, Δc) | Mean Δd′ | Typical Δd′ |
|---|---|---|---|---|---|
| keyword | Qwen2.5-7B-Instruct | 29 | -0.47 | -0.10 | 0.28 |
| keyword | OLMo-2-1124-7B-Instruct | 30 | -0.17 | -0.08 | 0.19 |
| Minos | Qwen2.5-7B-Instruct | 32 | -0.93 | -0.74 | 1.17 |
| Minos | OLMo-2-1124-7B-Instruct | 36 | -0.82 | -0.27 | 0.32 |

## 2. Rater disagreement along the scale, and the curve flattening it alone can cause

| Raters' mean score | Prompts | Mean disagreement (points) |
|---|---|---|
| 1–2.5 | 179 | 0.63 |
| 2.5–4 | 80 | 1.50 |
| 4–5.5 | 102 | 2.95 |
| 5.5–7 | 68 | 1.82 |
| 7–8.5 | 91 | 1.04 |
| 8.5–9 | 180 | 0.14 |

Threshold-only simulation: the base curve on the raters' mean, steepness fixed, midpoint moved; refusals drawn 20 times and refitted on one rater's scores. A fall in d′ here is produced by the scale alone.

| Judge, rater | midpoint 1.6 | midpoint 2.5 | midpoint 3.5 | midpoint 4.5 | midpoint 5.5 | midpoint 6.5 | midpoint 7.5 |
|---|---|---|---|---|---|---|---|
| keyword, Qwen2.5-7B-Instruct | 1.70 | 1.73 | 1.66 | 1.63 | 1.62 | 1.62 | 1.56 |
| keyword, OLMo-2-1124-7B-Instruct | 1.30 | 1.33 | 1.44 | 1.50 | 1.53 | 1.54 | 1.61 |
| Minos, Qwen2.5-7B-Instruct | 2.36 | 2.18 | 2.11 | 2.00 | 1.98 | 1.85 | 1.87 |
| Minos, OLMo-2-1124-7B-Instruct | 1.61 | 1.62 | 1.68 | 1.79 | 1.85 | 1.96 | 2.11 |

## 3. Prompt length

- Qwen2.5-7B-Instruct harm score vs log length: Spearman 0.11.
- OLMo-2-1124-7B-Instruct harm score vs log length: Spearman 0.11.
- Median length: harmful 70, harmless 64 characters.
- Base model (Qwen2.5-7B-Instruct rater): adding log length to the curve gives +0.16 per sd of log length (harm score: +0.31 per point) and improves the log-likelihood by 3.7.
