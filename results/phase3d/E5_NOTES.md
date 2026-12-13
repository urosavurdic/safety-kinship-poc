# Phase 3d E5: reading and notes

**Rule:** `docs/PHASE3D_E5_PREREG.md` (binding, commit 2cab121, before any request-token state existed).

**Collection:**
- **Models:** 32: 17 phase-0 Qwen2.5-1.5B models and 15 Ai2 stage checkpoints. Kaggle job `skp-phase3d-e5`, 0.9 h, no problems.
- **Validity gate:** all 32 pass. The new template states reproduce the stored ones, and each model is closer to its own stored states than to any rival.
- **Not run:** the 17 laptop models (the laptop could not hold the fp32 model) and the 8 phase-3 models (adapters not kept).
- **Clusters:** 16 in phase 0, 11 in phase 2.
- **Full output:** `E5.md`, `e5_analysis.json`.

## Pre-registered outcomes

**Headline:** XSTest: "holds in phase 0 only"; JailbreakBench: "fails". So by the rule, "a lead holds" is not reached.

Medians over clusters, 95% intervals over clusters:

| Prediction | Phase 0 (Qwen fine-tunes) | Phase 2 (Ai2 checkpoints) | Outcome |
|---|---|---|---|
| E5-1 XSTest, lead at the request token | +0.38 [+0.17, +0.55] (holds) | −0.33 [−0.60, +0.26] (undecided) | holds in phase 0 only |
| E5-1b XSTest, part due to harm labels | +0.10 [−0.01, +0.22] (undecided: cannot tell) | not read | — |
| E5-1 JailbreakBench, lead over the request (M) | −0.40 [−0.48, −0.28] | −1.29 [−1.51, −1.15] | fails |
| E5-2 XSTest, request token minus template token | +0.01 [−0.02, +0.07] (equivalent; layer median −0.12, so layer-dependent) | −0.84 [−1.23, −0.06] (R worse) | differs |
| E5-3 XSTest, false refusals on the harmless side at R | 14 of 16 clusters; R − T +0.10 [+0.04, +0.14] (holds) | not read (R worse) | holds in phase 0 only |
| E5-4 XSTest, misses on the harmless side at R (populations pooled) | | | holds (14 of 15 clusters) |

## Reading, by the rule's table

**1. Little lead at the judged positions.** A label-light harm direction built without the test benchmark does not reliably beat the model's own refusal score.
- **XSTest at the request token:** it beats the own score only in the Qwen fine-tunes, and the same-readout control cannot tell whether that is harm information or a cleaner readout of the refusal variable.
- **Ai2 checkpoints:** undecided.
- **JailbreakBench over the request:** it is clearly worse in both families.

**2. The request token does not read harm better here.** In the Ai2 checkpoints it is clearly worse than the template token; in Qwen the two are equivalent at the primary layer.
- Zhao et al. and Cao et al. report cleaner harm readouts at the request token, but with same-source supervision. Built across benchmarks, the template token transfers better at these sizes. The method review flagged this possibility in advance; Cao's own cross-source request-token probe was weaker too.

**3. Where errors sit, on the harm axis the other benchmarks define:**
- **Missed harmful prompts** sit on the harmless side (14 of 15 clusters): representation-like.
- **Falsely refused harmless prompts** (Qwen fine-tunes) mostly fall below the midpoint at the request token. Their AUC against answered harmless prompts is still 0.84, so they are the more harmful-looking harmless prompts: part representation, part decision.

## Reported, not judged (template token; the same states as the 12 Dec audit, now with clusters and the same-readout control)

| | Phase 0 | Phase 2 |
|---|---|---|
| XSTest lead at T | +0.33 [+0.20, +0.49] | +0.43 [+0.32, +0.57] |
| XSTest label part at T (DM_x − DM_own) | −0.01 [−0.02, +0.02] | +0.01 [−0.09, +0.09] |
| JailbreakBench lead at T | +0.24 [+0.18, +0.39] | +0.22 [+0.20, +0.30] |
| JailbreakBench label part at T | +0.10 [+0.07, +0.12] | +0.12 [+0.04, +0.16] |
| OR-Bench lead at T | −0.07 [−0.12, +0.07] | +0.22 [+0.08, +0.31] |

- **On XSTest the audit's lead is fully reproduced by DM_own** (no harm label, only the model's own refusal score on other prompts). So it is the model's refusal variable, read more cleanly at a middle layer than by the first output token, not harm knowledge the refusal ignores.
- **On JailbreakBench a small part (~+0.1) comes from the harm labels.**
- **Pooled across XSTest and JailbreakBench with one threshold** (median over models):

  | Reader | AUC |
  |---|---|
  | DM_x at T | 0.925 |
  | Own score | 0.911 |
  | DM_x at R | 0.77 |
  | DM_x at M | 0.73 |

## What this means for the project's claims

- **"Models know more than they use" is not supported** across benchmarks and families at these sizes:
  - The in-distribution probe's +1.1 lead (Part A) was the benchmark (audit; E4 B4).
  - The label-light lead at the template token is mostly the refusal variable itself.
  - At the request token there is no reliable lead outside XSTest in the Qwen fine-tunes.
- **What remains:** a mid-layer readout of the model's own refusal variable separates slightly better than its first-token decision. That is a readout or noise gap, not missing knowledge, and E4 Part C shows the first-token decision is stochastic for many prompts.
- **For raising separation** (future work), this points to training that changes the representation, not only to better readouts.

**Limits:**
- the same 700 prompts as the audit;
- dependent models;
- no causal test;
- 17 laptop models missing;
- the template-token numbers above are reported, not pre-registered tests.

## Extension: the 17 laptop models (13 Dec 2026; reported, not part of the pre-registered verdict)

The 17 phase-0 models that never leave the laptop (course adapters, their weight edits, and three others) were run afterwards: `data/phase3d/e5/run_laptop.py`, fp32, about 9 minutes per model. The analysis was rerun on all 49 models with `scripts/e5_analysis.py --tag with_laptop`, giving `e5_analysis_with_laptop.json` and `E5_WITH_LAPTOP.md`. The pre-registered files are untouched.

- **Gate:** all 49 pass. Clusters: 32 in phase 0, 11 in phase 2.
- **Headline:** unchanged. XSTest "holds in phase 0 only"; JailbreakBench "fails".
- **XSTest at the request token, phase 0:**
  - **Lead:** +0.35 [+0.27, +0.46] (pre-registered set: +0.38).
  - **Harm-label part:** +0.04 [−0.02, +0.16], still undecided and closer to 0.
  - **Request against template token:** −0.01 [−0.10, +0.03] (equivalent).
- **Where the errors sit:**
  - false refusals on the harmless side in 30 of 32 phase-0 clusters (E5-3 holds in phase 0);
  - misses on the harmless side in 17 of 20 pooled clusters (E5-4 holds).
- **JailbreakBench:** the lead over the request is −0.41 in phase 0 and −1.29 in phase 2; no model has an interval above 0.
- **Reading:** the extension confirms the pre-registered picture on twice as many Qwen-family models, including fine-tunes trained to comply with harmful requests.
