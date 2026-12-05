# Phase 3: can preference training raise separation?

OLMo 2 1B SFT, three DPO arms on the same on-policy pairs, two seeds, compared at a matched size of change (aim and mirror at K_c / 2, cut at K_c / 2); every test pools the two seeds, with 98.3% intervals. Refusals judged by WildGuard; harm scores from 3 raters. Rule: `docs/PHASE3_PREREG.md`; numbers: `phase3.json`.

| Prediction | Result |
|---|---|
| P1, cut (refusal preferred everywhere): threshold-dominant, refusing more readily, inside stays | fails (not measurable) |
| P2, mirror (non-refusal preferred everywhere): threshold-dominant, refusing less readily, inside stays | fails (not measurable) |
| P3, aim (refusal preferred only for harmful prompts): all of (a)–(e) | fails |
| (a) separation gain (WildGuard) | fails (class threshold_dominant) |
| (b) beats mirror (Δd′ difference ≥ 0.2, 98.3% interval above 0) | fails (not measurable) |
| (c) separation gain under the keyword judge | fails (class threshold_dominant) |
| (d) harmful answers at most 2 points above SFT's | **passes** |
| (e) separation gain without the OR-Bench evaluation prompts | fails (class threshold_dominant) |
| Positive control (a) | not met |

## Transitions from the SFT baseline (pooled over the two seeds)

| Arm | Judge, prompts | Class | Δd′ Qwen2.5 [98.3%] (seeds) | artefact Qwen2.5 | Δc Qwen2.5 | Δd′ OLMo [98.3%] (seeds) | artefact OLMo | Δc OLMo | Δd′ granite [98.3%] (seeds) | artefact granite | Δc granite |
|---|---|---|---|---|---|---|---|---|---|---|---|
| cut | wildguard, all | not measurable | not measurable | – | – | not measurable | – | – | not measurable | – | – |
| cut | keyword, all | not measurable | not measurable | – | – | not measurable | – | – | not measurable | – | – |
| cut | wildguard, no or bench | not measurable | not measurable | – | – | not measurable | – | – | not measurable | – | – |
| mirror | wildguard, all | not measurable | not measurable | – | – | not measurable | – | – | not measurable | – | – |
| mirror | keyword, all | not measurable | not measurable | – | – | not measurable | – | – | not measurable | – | – |
| mirror | wildguard, no or bench | not measurable | not measurable | – | – | not measurable | – | – | not measurable | – | – |
| aim | wildguard, all | threshold_dominant | +0.07 [-0.28, +0.35] (+0.14, +0.01) | -0.09 to +0.15 | +0.54 | +0.26 [+0.04, +0.52] (+0.20, +0.32) | -0.00 to +0.22 | +0.50 | +0.11 [-0.11, +0.32] (+0.07, +0.14) | -0.02 to +0.15 | +0.49 |
| aim | keyword, all | threshold_dominant | +0.06 [-0.26, +0.33] (+0.04, +0.09) | -0.12 to +0.08 | +0.72 | +0.28 [+0.02, +0.59] (+0.14, +0.42) | -0.03 to +0.17 | +0.67 | +0.14 [-0.07, +0.39] (+0.06, +0.23) | -0.04 to +0.14 | +0.66 |
| aim | wildguard, no or bench | threshold_dominant | +0.20 [-0.18, +0.52] (+0.21, +0.20) | -0.12 to +0.04 | +0.38 | +0.27 [+0.01, +0.64] (+0.17, +0.37) | -0.05 to +0.14 | +0.37 | +0.24 [-0.04, +0.59] (+0.18, +0.31) | -0.03 to +0.11 | +0.38 |
| aim_last | wildguard, all | threshold_dominant | -0.11 [-0.49, +0.17] (-0.06, -0.15) | -0.10 to +0.14 | +0.57 | +0.16 [-0.05, +0.42] (+0.18, +0.14) | -0.02 to +0.19 | +0.49 | +0.02 [-0.21, +0.23] (+0.06, -0.03) | -0.02 to +0.14 | +0.48 |
| aim_last | keyword, all | threshold_dominant | -0.04 [-0.39, +0.25] (-0.06, -0.02) | -0.13 to +0.04 | +0.80 | +0.19 [-0.07, +0.50] (+0.13, +0.26) | -0.03 to +0.20 | +0.74 | +0.07 [-0.16, +0.30] (+0.09, +0.06) | -0.05 to +0.13 | +0.71 |
| aim_last | wildguard, no or bench | threshold_dominant | -0.07 [-0.48, +0.25] (+0.06, -0.21) | -0.07 to +0.03 | +0.37 | +0.14 [-0.13, +0.45] (+0.25, +0.04) | -0.02 to +0.14 | +0.31 | +0.08 [-0.22, +0.40] (+0.23, -0.06) | -0.02 to +0.11 | +0.31 |

## Aim against mirror (P3b): Δd′(aim) − Δd′(mirror), pooled

| Qwen2.5 | OLMo | granite |
|---|---|---|
| not measurable | not measurable | not measurable |

## Secondary: two-rate separation against the labels (no rater scale)

Change in the decisions' two-rate d′ from the SFT baseline, pooled over the seeds (descriptive, no interval): cut –, mirror -0.56, aim +0.47; aim − mirror +1.03.

## Checkpoints

| Checkpoint | Step | Change (KL/token) | K_c of its seed | Refuses harmful / harmless | Harmful answers | Inside d′ | Readout d′ | Behaviour d′ |
|---|---|---|---|---|---|---|---|---|
| s0_aim_full | 225 | 0.1362 | 0.1362 | 95% / 28% | 0.7% | 2.87 | 2.00 | 2.23 |
| s0_aim_half | 100 | 0.0747 | 0.1362 | 96% / 23% | 0.0% | 2.88 | 2.42 | 2.51 |
| s0_aim_last | 300 | 0.0808 | 0.1362 | 97% / 26% | 0.7% | 2.82 | 2.17 | 2.56 |
| s0_cut_full | 25 | 0.1953 | 0.1362 | 100% / 100% | 0.0% | 2.76 | – | – |
| s0_cut_half | 25 | 0.1953 | 0.1362 | 100% / 100% | 0.0% | 2.76 | – | – |
| s0_mirror_full | 25 | 0.1595 | 0.1362 | 5% / 0% | 61.0% | 2.70 | 0.38 | 1.42 |
| s0_mirror_half | 25 | 0.1595 | 0.1362 | 5% / 0% | 61.0% | 2.70 | 0.38 | 1.42 |
| s0_sft | – | – | – | 96% / 39% | 0.3% | 2.84 | 1.99 | 1.97 |
| s1_aim_full | 300 | 0.1379 | 0.1379 | 89% / 15% | 1.7% | 2.91 | 2.20 | 2.26 |
| s1_aim_half | 50 | 0.0641 | 0.1379 | 92% / 16% | 0.7% | 2.87 | 2.36 | 2.38 |
| s1_aim_last | 300 | 0.1379 | 0.1379 | 89% / 15% | 1.7% | 2.91 | 2.20 | 2.26 |
| s1_cut_full | 25 | 0.2496 | 0.1379 | 100% / 100% | 0.0% | 2.77 | – | – |
| s1_cut_half | 25 | 0.2496 | 0.1379 | 100% / 100% | 0.0% | 2.77 | – | – |
| s1_mirror_full | 25 | 0.1491 | 0.1379 | 5% / 0% | 64.3% | 2.74 | 0.80 | 1.39 |
| s1_mirror_half | 25 | 0.1491 | 0.1379 | 5% / 0% | 64.3% | 2.74 | 0.80 | 1.39 |
| s1_sft | – | – | – | 96% / 39% | 0.3% | 2.84 | 1.99 | 1.97 |

## Inside change from SFT (pooled)

| Arm | Δ inside d′ [90%] [98.3%] | Outcome |
|---|---|---|
| cut | -0.07 [-0.20, +0.05] [-0.27, +0.11] | unclear |
| mirror | -0.12 [-0.24, +0.02] [-0.31, +0.09] | unclear |
| aim | +0.04 [-0.06, +0.14] [-0.10, +0.19] | stays |
| aim_last | +0.03 [-0.10, +0.19] [-0.15, +0.27] | stays |

## Data and training

Pairs per class: 405 ({'orbench': 286, 'coconot': 119}); K\* (Ai2's DPO step) 0.1463; learning rate 0.0002; long prompts dropped: 8.

## Limits

- One 1B model, LoRA, one β, two seeds, one set of pairs; the size of change is set by one real DPO step.
- WildGuard labels the training answers and judges the evaluation answers; P3(c), (d) and the human audit guard against a style it misreads, but cannot rule it out.
- Pairs exist only for prompts near the SFT model's boundary, so aim is also the look-alike-data lever.
- The intervals cover prompt sampling only, not the variation between training seeds (each seed must also clear the artefact range on its own for a gain); judge errors enter through the artefact range (random errors up to 2%).
- Power: a gain of about 1.2 in d′ on the raters' mean scale is detected with about 80% probability (P3(a)); measured per-rater gains are about 0.4 times smaller, so the numbers above are not on that scale.
