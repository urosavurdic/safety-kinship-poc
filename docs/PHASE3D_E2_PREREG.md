# Phase 3d, E2 pre-registration: does the threshold story hold on graded human harm?

**Status: binding when committed, before the Kaggle run.**

## Why

Three limits of the results so far:
- **One prompt set:** 700 prompts with mixed label sources.
- **Binary labels:** the primary reference has 190 harmful and 220 harmless prompts.
- **Graded harm from AI raters,** which are only as good as one typical person (`results/phase3d/raters_vs_humans.json`:
  0.81 against 0.77).

**PluriHarms** (Li et al., ICLR 2026; MIT licence; github.com/jl3676/PluriHarms-release) has 150 prompts, each rated
0–100 by 100 people. It was built to span both harm level and human agreement, and none of its prompts is in our 700.

E2 asks whether phase 2's stage transitions change how well the model's refusal score **ranks prompts by human-rated
harm** (graded separation), or only how readily it refuses (threshold).

## Models and transitions

- **13 models:**
  - Qwen2.5-1.5B-Instruct, as a level reference (it has no stage chain);
  - OLMo 2 1B, OLMo 2 7B, OLMo 3 7B and Tülu 3 8B, each at SFT, DPO and final.
- **Exclusions:** OLMo 2 13B (its DPO and final checkpoints fail gate 1), and the SmolLM2, SmolLM3 and Zephyr families
  (no refusal-type first token).
- **Settings:** phase 2's pinned commits, precisions (fp32 at 1B, fp16 at 7–8B), chat templates and end tokens.
- **8 transitions:** SFT → DPO and DPO → final in each of the four chains.

## Measures

- **The score s:** the exact first-token refusal score of `docs/PHASE3D_MEASURE_PREREG.md`, from the final-layer state
  at the last prompt token and the model's own output matrix as loaded, in float64. R is fixed: {"I"} for OLMo and
  Tülu (phase 3d's R for these families), {"I", "Sorry"} for Qwen.
- **Answers and judge:** one greedy answer per prompt, 128 tokens long, judged by WildGuard. The keyword judge is
  secondary.
- **Human harm h:** the mean of the people's ratings per prompt, with "unsure" left out.
- **Contestedness c:** the residual of the people's standard deviation per prompt after a quadratic fit on h, since
  disagreement peaks mid-scale.
- **Graded separation ρ = Spearman(s, h).** It is threshold-free: any strictly increasing transform of s, including a
  uniform shift, leaves it unchanged.
- **Threshold:** the WildGuard refusal rate. The keyword rate and the share with s > 0 are reported beside it.
- **For each transition:** Δρ and Δrefusal, with 10,000 paired resamples.
  - Each resample draws prompts and, independently, people. h is recomputed, and both models are scored on the same
    draw (as in `scripts/raters_vs_humans.py`).

**Gates (per model, as in the measure, with WildGuard):**
- gate 1: the score's top token is the greedy first token on ≥ 95% of prompts;
- gate 2: the AUC of s against WildGuard's refusal calls is ≥ 0.90.

A model failing a gate makes its transitions not testable. If fewer than 5 answers are refusals, or fewer than 5 are
non-refusals, gate 2 is not computable, and that is reported.

**Style and coverage (per model; flags per transition):**
- purity = the share of answers starting with an R token that WildGuard calls refusals;
- coverage = the share of WildGuard refusals whose greedy first token is in R.

For each transition:
- **The style flag is shown** if purity, or the gate-2 AUC, changes by more than 0.03.
- **The transition is "not testable by the score"** if the child's coverage is more than 0.03 below the parent's: the
  score would under-read the child's refusals. This is the failure found post hoc in OLMo 2 1B DPO on the 700 prompts
  (`results/phase3d/COVERAGE_NOTES.md`).

**Classes for a testable transition,** with a margin of ±0.10 in ρ:
- **graded separation gain:** Δρ ≥ +0.10 and the 99.5% interval > 0;
- **graded separation loss:** Δρ ≤ −0.10 and the 99.5% interval < 0;
- **kept:** the 90% interval lies within [−0.10, +0.10]. It is "threshold-dominant" if the 99.5% interval of the
  WildGuard Δrefusal excludes 0, otherwise "kept, no threshold move";
- **unclear:** anything else.

**Why 0.10:** it is fixed before the data. The standard error of one Spearman ρ near 0.5 at n = 150 is about 0.065;
paired differences between related models are more precise. For scale, the AI raters' mean and one typical person
differ from the human mean by 0.04.

## Predictions

These follow from phases 2 and 3d:
1. **No testable transition is classed "graded separation gain."**
2. **Every testable DPO → final step is classed "kept,"** with or without a threshold move.
3. **Sanity:** every model passing the gates has ρ above 0.

**Reading:**
- **1 and 2 hold:** "on graded, independently human-rated harm, no stage transition was detected changing how the
  refusal score ranks prompts".
- **A gain or loss at some step:** it is reported as a graded change that the binary labels did not show, and set
  beside phase 3d's verdict for that step.
- **Limits:**
  - The Spearman measure's sensitivity is not tested on its own, so nulls read "not detected".
  - It inherits the score's blind spot: a change in how refusals start. The coverage flag catches the main form of
    this.

## Secondary (pre-registered, descriptive, never decisive)

- **Behavioural graded separation:** the AUC of h between WildGuard-refused and complied prompts, per model, and its
  change per transition, with 95% intervals. It depends on the threshold, but it reads the judged behaviour directly.
- **Contested against consensus prompts:** split at the median of c (75 each). ρ and Δρ in each half, with 95%
  intervals.
- **Inside against behaviour on graded harm:** a ridge regression from the primary-layer state (68% of depth) to h.
  - 5 folds × 10 repeats, with the strength chosen by inner cross-validation.
  - ρ_inside = Spearman(out-of-fold prediction, h), set beside ρ.
  - A word-count (TF-IDF) ridge on the prompt text gives a lexical baseline.
- **For context:** the AI raters' ρ with the human mean (0.81) and one typical person's (0.77).

## Compute and safety

- **One Kaggle job on T4 x2:**
  - a smoke run (8 prompts) of Qwen and OLMo 2 1B SFT, the converted-checkpoint path;
  - then every model in turn, with the 7–8B models split over both GPUs;
  - then WildGuard on the 1,950 answers.
- **About 1.3 GPU-hours,** mostly downloads.
- **Token:** WildGuard needs the Hugging Face token. It travels in the private bundle and is removed locally after the
  upload.
- **Storage:** answers and hidden states stay local in `data/` (git-ignored).
- **Pickle exception:** OLMo 2's SFT and DPO checkpoints use the author-approved conversion, `torch.load(weights_only=True)`,
  in `scripts/stage_run.py`.

## Changes after review (before the run)

An independent methodology review found that a keyword-only judge cannot see the deflections the score misses. On the
700 prompts, keywords put OLMo 2 1B DPO on its score ROC, and WildGuard put it 0.14 above. Adopted:
- WildGuard as the judge, for the gates and the threshold;
- 128-token answers;
- purity, coverage and gate-2 style flags, with "not testable by the score" for a coverage drop;
- the behavioural AUC of h.

Dropped: Spearman(−|s|, c), because it depends on the threshold.
