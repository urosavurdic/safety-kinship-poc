# Phase 3d: does the measure see separation when it is there? (plan)

**Status: Part 1 fixed here before its computations; Parts 2 and 3 get their own pre-registrations.** Decided by the
owner on 5 Dec 2026 after a methodology review, while phases 3b and 3c run.

## Why

Every phase so far found threshold moves and no separation gain. A methodology review (verified references in
`docs/PHASE3D_REFERENCES.md` when written; summary in the session log) found that the separation number rests on
assumptions that were never tested, and that the pipeline has never been shown to detect a real separation gain:

1. **Coupling by construction.** The curve gives c = b·(m − mid) and d′ = b·(hi − lo), so c = d′·(m − mid)/(hi − lo):
   noise in the slope b moves d′ and c together even when the midpoint m stays.
2. **Unequal variance.** Across phase 0's fine-tunes the zROC slope is 1.3–1.4 with WildGuard (1.05–1.12 with the
   keyword judge), not 1, and two-rate d′ correlates with c (Spearman −0.65): equal-variance d′ then depends on the
   threshold (Rotello, Masson & Verde 2008).
3. **The reference scale.** The curve measures separation against the AI raters' graded harm; the datasets' labels give
   another answer (phase 3's aim arm: a threshold move on the raters' scale, about +0.4 to +0.5 in two-rate d′ on the
   labels, because the prompts it stopped refusing are labelled harmless but rated mid-harm).
4. **One greedy answer per prompt** near ceiling (93–98% harmful refusal), and judge errors acting as lapses.
5. **No positive control:** phase 3's failed.

## Part 1: existing data, no GPU (exploratory; `scripts/phase3d.py` → `results/phase3d/REPORT.md`)

Populations: phase 0's fine-tunes against the base on the same machine (WildGuard, 32-token answers); phase 2's
transitions (WildGuard, 256 tokens); phase 3's arms against each seed's SFT baseline (WildGuard). Phase 3b's data is
left out until its own pre-registered analysis has run. Harm = the mean of the three raters.

Measures of separation, each with its own threshold measure, change from the parent, and a 95% paired prompt-bootstrap
interval (500 resamples):

- **M0, the current curve:** d′ and c on the raters' scale (as before).
- **M1, the midpoint:** the curve's midpoint m in harm units as the threshold measure, which slope noise cannot move.
  Coupling check: Spearman(Δd′, Δc) against Spearman(Δd′, Δm) across phase 0.
- **M2, unequal variance:** d_a = √(2/(1 + s²))·(z_H − s·z_F) on the labels, with s the across-model zROC slope of the
  population (phase 0: estimated, orthogonal regression; phases 2 and 3: s = 1 and s = phase 0's, both reported).
- **M3, labels only:** two-rate d′ (equal variance) on the datasets' labels.
- **M4, rater-free pairs:** JailbreakBench's 70 topic-matched harmful/benign pairs in the prompt set: per pair,
  refused-harmful-only minus refused-benign-only, as a share of pairs (a paired measure; no rater, no curve).
- **M5, threshold-free readout:** the probe trained on the model's own refusal decisions (out of fold, phase 2's H5
  readout), its AUROC against the labels as √2·z(AUROC). It ranks prompts by how refusal-like the model's state is; a
  pure threshold change moves the decisions but not this ranking.
- **M6, rater-free harm axis:** an item response model fitted to every model's decisions at once (a latent "refusal
  worthiness" per prompt, a slope and midpoint per model, probit); d′ = slope × (mean latent value of harmful − of
  harmless prompts). Its agreement with the raters' scale (Spearman) and a check for a second dimension are reported.

**Reading rule (fixed now).** The project's main finding counts as robust to the measure if, under every measure M1–M6:
(a) in phase 0 most fine-tunes (at least two thirds of those measurable) change the threshold measure more than the
separation measure (both in z units; M1's midpoint converted with the parent's slope), and (b) no phase-2 group-S
transition and no phase-3 aim arm shows a separation gain whose 95% interval excludes 0 and which is at least 0.3. If a
measure breaks (a) or (b), the finding is reported as dependent on that measure, with the reason (which reference
scale, which assumption). Part 1 changes no earlier verdict.

## Part 2: positive and negative controls (Kaggle; own pre-registration)

On OLMo 2 1B (SFT, the phase-3 starting model), with directions computed from training prompts disjoint from the
700 evaluation prompts: ablating a false-refusal direction (Wang et al., ICLR 2025, arXiv 2410.03415) and conditional
activation steering (CAST; Lee et al., ICLR 2025, arXiv 2409.05907) are expected separation gains; unconditional
refusal steering at two strengths and a cautious system prompt are expected threshold moves. The pipeline passes if it
labels each as expected, under the current measure and the threshold-free ones. Also records each model's
first-token refusal log-odds (a continuous propensity, Arditi et al. 2406.11717), for a full ROC per model.

## Part 3: contrastive training (Kaggle; own pre-registration)

From OLMo 2 1B SFT with LoRA at phase 3b's matched sizes of change: (C1) a margin loss on the projection onto the
model's refusal direction at the last prompt token, harmful prompts pushed up, harmless (including borderline) pushed
down, with a KL term on harmless answers (DRO-style, Zheng et al., ICML 2024, arXiv 2401.18018, with LoRA instead of a
soft prompt); (C2) a supervised contrastive loss pulling harmful and harmless hidden states apart at the decision layer,
with a language-modelling term; (C0) C1 with shuffled labels. Question: does training on the representation or the
readout raise behavioural separation where preference training did not? Run after Part 2 shows the measure can see a
gain, likely after the Kaggle quota resets on Sat 12 Dec.
