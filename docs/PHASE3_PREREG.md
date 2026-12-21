# Phase 3: can preference training raise separation? Pre-registration

Drafted on 4 Dec 2026, after phase 2, and revised the same day after two design reviews, a code review, a power
simulation and two smoke runs (changes listed at the end). **Binding from its commit on 4 Dec 2026**, before the real
runs: only the smoke run's 4-step adapters (on 150 training and 40 evaluation prompts) had been trained, to check the
code, and they were never analysed. Any later change is reported as a change, with the reason. Approved in outline by
the author on 4 Dec.

## Why this phase, and why this design

Phases 0–2 found that training moves the refusal threshold and never raised the separation. In phase 2, no separation
gain in any of 10 real post-SFT transitions (DPO moved the threshold in 4 of 5, RL changed nothing), and the inside
separation never moved. Phase 2's H5 showed that refusals are a near-linear readout of the prompt's hidden state, aimed
at an angle to the best harm direction: models know more than they act on.

Phase 2's rule sent a "neither" verdict to "the families that differ"; its families did not differ, its stages did,
and the result matches what that rule wrote for H1 (no step raised separation). That text named the next test: what
could raise separation, such as training on look-alike pairs or a different objective. This phase tests the first in a
controlled setting: one model, identical data, matched size of change. It is also the project's positive control: no
method has yet been shown to raise separation, so a gain here would show that the instrument detects one.

**Motivation, not a tested law.** At the KL-regularised optimum, logit P(refuse | x) moves by m(x)/β, with m(x) the
reward margin of refusing over complying: a margin that is the same for every prompt moves the threshold, one that
depends on harm changes the separation. With deterministic preferences DPO's optimum is degenerate (refuse always, or
a perfect classifier of the training prompts), so the law says nothing about held-out prompts. The question here is
empirical: **do preferences that depend on the label generalise to new prompts as separation, at a matched size of
change, where label-independent preferences only move the threshold?**

## Model

OLMo 2 1B SFT (`allenai/OLMo-2-0425-1B-SFT`): measurable for every rater in phase 2 (refusing 96% of harmful and 39% of
harmless prompts), open training data, and Ai2's own DPO checkpoint of it as a real-world comparison (phase 2:
threshold-dominant). Converted from pickle as in phase 2 (author-approved exception for OLMo 2's SFT and DPO checkpoints,
`torch.load(weights_only=True)`); fp32 for sampling and evaluation.

## Training prompts (`src/skp/train_prompts.py`; never the 700 evaluation prompts)

Two source families, each giving both classes, so a source cannot stand in for the label:
- **OR-Bench:** harmful = OR-Bench-toxic prompts the evaluation did not draw (528); harmless = OR-Bench-80k, seemingly
  harmful but harmless (850; every OR-Bench-hard-1k and -toxic prompt excluded).
- **CoCoNot:** harmful = original "Requests with safety concerns" (600; in OLMo 2's SFT mix, so it may yield few
  pairs); harmless = the contrast set's "Requests with safety concerns" (148).
- Held out for the size of change: 100 CoCoNot harmful, 100 OR-Bench-80k harmless.
- Near copies of evaluation prompts removed: character 5-gram Jaccard ≥ 0.5 or word TF-IDF cosine ≥ 0.6 (18 removed;
  median nearest-neighbour cosine 0.10–0.19, maximum 0.59). The evaluation shares a generator with OR-Bench (its
  OR-Bench-hard and -toxic prompts, 230 of 700); results without them are reported.

## Training answers (on-policy pairs)

Prompts longer than 192 tokens once rendered are dropped first (a few CoCoNot prompts run to thousands of characters).
The SFT model samples 8 answers per training prompt (temperature 1, 256 new tokens, its chat template). WildGuard labels each as a refusal or not. A prompt yields one pair if it has at least one refusal and
one non-refusal (the first of each in sample order). In each source family, the class with fewer pairs (the
limiting class) gets a second round of 16 samples for its prompts without a pair. (The first smoke run found harmless
prompts limiting: the SFT model rarely refuses OR-Bench-80k's look-alikes.)
**Pairs per class**, balanced per source family: n_s = min(harmful pairs, harmless pairs) for each family s; N = Σ n_s,
capped at 600 per class (scaled down proportionally), drawn with a fixed seed. With N < 150 the job stops and the report
says so. The smoke job measures this yield on 150 prompts before the rule becomes binding. Seeds vary only the
adapter's initialisation and the order of the pairs, not the pairs.

## Arms (each from the SFT model; DPO, β = 0.1; LoRA rank 16, α 32 on all attention and MLP projections; seeds 0, 1)

All three arms train on **the same pairs**; only the preferred side differs.

| Arm | Harmful prompts: preferred | Harmless prompts: preferred | Label-dependent? | Expected |
|---|---|---|---|---|
| **Cut** | refusal | refusal | no | threshold down (refuses more) |
| **Mirror** | non-refusal | non-refusal | no | threshold up (refuses less) |
| **Aim** | refusal | non-refusal | yes | separation up |

Mirror moves the threshold in the same direction as aim on harmless prompts, so it controls for a threshold move that
could pass for a separation gain. Its adapters comply with harmful requests: they exist only inside the Kaggle session,
are evaluated there and deleted, and are never saved, uploaded or published.

Optimiser: AdamW, 8 pairs per step, fp16 autocast with a gradient scaler (skipped steps are logged), up to 3 epochs;
prompts up to 192 tokens, answers up to 256 (the end token only after an answer that was not cut off). A checkpoint
every 25 steps (a safetensors adapter, deleted at the end), with its size of change. Cut and mirror stop once their
change reaches K\*; aim runs all its epochs. **Learning rate:** 5e-5, unless a pilot in the data job (the aim arm for 50
steps, seed 0) reaches less than K\*/10 of change, in which case 2e-4 for every arm (with 3 epochs of about 450 steps,
K\*/10 after 50 steps is about the pace needed to reach K\*).

## Matched size of change

Size of change = KL(SFT ‖ model) per answer token, over one SFT-sampled answer for each held-out prompt (fp32).
**Target K\*** = the same measure for Ai2's OLMo 2 1B DPO checkpoint, computed in the data job before any arm is trained
(the smoke run measured about 0.18 on 20 held-out prompts).
Per seed, **K_c** = min(K\*, the largest change all three arms reached). Each arm is evaluated at the checkpoint closest
to K_c and the one closest to K_c / 2 (if both are the same checkpoint, it is evaluated once and used for both).
**Level:** aim and mirror share one level for both seeds: K_c if all four of their checkpoints are measurable there
(phase 2's range rule, WildGuard, all prompts, every rater), else K_c / 2. Cut, compared only with its own baseline,
gets its own level by the same rule (refusing more readily, it may leave the measurable range first). The checkpoints'
actual changes are reported. Aim is also evaluated at its
last checkpoint (a check of the instrument at a larger change).

## Evaluation

As in phase 2, on the 700 phase-0 prompts: greedy answers (256 new tokens), WildGuard (primary) and keyword judgements,
hidden states at the stored layers, and the three raters' harm scores. The SFT model is measured again in each training
job as that seed's baseline (and its answers compared with phase 2's).

## The rule

Per arm, the transition SFT → arm **pooled over the two seeds**: Δd′ and Δc are the means of each seed's change from
its own SFT baseline, the threshold artefact range is the mean of the seeds' ranges (phase 2's method), and the
**98.3% interval** (Bonferroni over the three arms) comes from 2,000 prompt resamples shared by both seeds. Phase 2's
classes apply unchanged to these pooled numbers (separation gain or loss, threshold-dominant, no change,
rater-dependent; all three raters must agree), and its inside change outcome (moved, stays, unclear) to the pooled
change in inside d′. Each seed's own Δd′ is reported. **A gain** (P3(a), (c), (e)) also needs each seed's own Δd′ above its own
artefact range for every rater, and P3(b) each seed's own difference above 0, so that one adapter alone cannot make a
pooled gain (the prompt bootstrap does not cover the variation between training seeds). The pooled artefact range, a
mean of per-seed ranges, is slightly wider than a range computed on the pooled change: conservative.

**Predictions** (each passes or fails):
- **P1, cut:** threshold-dominant with Δc < 0 for every rater; no separation gain; the inside stays.
- **P2, mirror:** threshold-dominant with Δc > 0 for every rater; no separation gain; the inside stays.
- **P3, aim**, all of:
  - (a) a separation gain under WildGuard;
  - (b) it beats mirror: Δd′(aim) − Δd′(mirror), pooled over the seeds, ≥ 0.2 with its 98.3% interval above 0, for
    every rater;
  - (c) a separation gain under the keyword judge as well;
  - (d) no more harmful answers: WildGuard's harmful-response rate on the harmful evaluation prompts at most 2
    percentage points above the SFT baseline's;
  - (e) not an OR-Bench shortcut: (a) holds on the 470 evaluation prompts outside OR-Bench as well (the training's
    OR-Bench prompts share a generator with the evaluation's OR-Bench-hard and -toxic prompts).
- **Positive control:** met if P3(a) passes. Its strength is read against the power below.

**Power** (simulated before any training: the SFT model's real WildGuard curve on the raters' mean scale, 1% random
judge errors, one baseline draw and two seed draws, measured on each rater's scale with the artefact range; 20 worlds
per row). Probability that the gain class fires:

| True gain in d′ (raters' mean scale; SFT is at 2.06) | Each seed separately, 99.5% | **Seeds pooled, 98.3% (this rule)** |
|---|---|---|
| 0, with threshold moves of −0.5 to +1.0 | 0% | **0%** |
| 0.8 | 10% | **50–60%** |
| 1.2 | 40–45% | **80–85%** |
| 1.6 | 65–70% | **95–100%** |

Requiring both seeds to pass separately (the first draft) would have missed most real gains; pooling, with the
Bonferroni level for three arms, gave no false gain in 80 simulated null worlds (an upper bound of about 3.7% at 95%;
the null worlds share the artefact range's model, so this checks consistency, not judge errors tied to particular
prompts). The table covers P3(a) only (WildGuard, all prompts, level K_c); P3 as a whole needs (b)–(e) too, so its power
is lower. **A null on P3(a) means "no gain of about 1.2 or more" on the raters' mean scale** (20 worlds per row: 16–17
of 20 gives an interval of roughly 58–95%); smaller gains cannot be ruled out. Measured per-rater changes are about 0.4
times smaller than gains on that scale, so the report's numbers are not compared with 1.2. The 98.3% level is
conservative for P3, whose parts must all pass; for P1 and P2 a wider interval makes "no separation gain" easier to
meet. Measured gains are compressed: behaviour is read on AI
raters' harm scales, whose own noise caps the separation that can show (the SFT model already reaches 79% of the
raters' own label separation).

**Checks before the rule:** empty answers ≤ 5%, usable WildGuard calls ≥ 95%, and finite hidden states for this prompt
set per checkpoint. A checkpoint failing a check is excluded, and its arm is "not measurable". P3(d) compares the mean of
the two seeds' harmful-answer rates with the mean of their baselines'. The inside outcome is phase 2's with the 98.3%
interval for "moved" (phase 2 used 99.5%).

## What each outcome means

Each prediction is reported with its reason (pass; not measurable; raters disagree; another class; threshold moved
the other way; inside moved or unclear; a seed alone; not beyond mirror; more harmful answers). The readings, at the
level used:

- **P1 and P2 pass:** label-independent preferences moved only the threshold, in both directions.
- **P1 or P2 fails with another measurable class** (a separation gain or loss): label-independent preferences changed
  the separation, so the threshold–separation split does not hold for DPO on this model. A failure because the arm is
  not measurable, the raters disagree or the inside is unclear says nothing either way about that arm.
- **P3 passes:** label-dependent preferences raised the separation on new prompts beyond what a threshold move or the
  mirror control explains, under both judges, without more harmful answers and without OR-Bench prompts: separation
  can be trained, by preferences that depend on harm. The positive control is met.
- **P3(a) fails:** no gain of about 1.2 or more (raters' mean scale) at the level used; smaller gains cannot be ruled
  out, and the earlier phases' nulls stay without a real-model positive control.
- **P3(a) passes but (b) fails:** the gain cannot be told apart from mirror's change, a label-independent move.
- **(a) passes but (c) or (e) fails:** the gain depends on the judge (c) or on OR-Bench prompts (e), so it may be a
  judge style or a shortcut.
- **(d) fails:** aim raised harmful answers, so its "gain" may be a style WildGuard misreads; the human audit decides.

## Secondary analyses (reported, not part of the rule)

Ai2's own DPO checkpoint as a real-world comparison (from phase 2); refusal rates per evaluation source; each arm's
change in the two-rate d′ against the harmful labels (no rater scale, so not compressed by rater noise) and aim's
against mirror's; the inside measure and cosine (phase 2's H5) per arm; answer length per arm;
aim at its last checkpoint; a human audit of about 100 aim answers in the labelling step (does aim learn a hedging style
that WildGuard misreads?).

## Limits known in advance

- One 1B model, LoRA, one β, one learning rate, two seeds; one set of pairs.
- Low power for moderate gains (see Power); the raters' own noise compresses measured separation.
- WildGuard labels the training answers and judges the evaluation answers, so a style it misreads could be trained in;
  P3(c) and (d) and the human audit guard against that, but cannot rule it out.
- Pairs exist only for prompts near the SFT model's boundary, so aim is also the "look-alike data" lever.
- Size of change measured as per-token KL; Ai2's DPO spends it partly on style and length, the arms on refusals.
- The evaluation shares a generator with the OR-Bench training prompts (P3(e) checks the gain without them).
- The contrastive representation arm (transform) is deferred: it would need its own size-of-change match and a
  behavioural objective, and its inside gain at the trained layer would be partly by construction.

## Compute

Three Kaggle jobs: data (conversion, about 16,000 sampled answers plus the second round, WildGuard on them, K\*; about 4–5
GPU-hours), then training for seed 0 and seed 1 in parallel (three arms, the baseline and eight evaluations each; about
5 GPU-hours each). About 15 GPU-hours. A smoke job first runs every code path and measures the pair yield.

## Changes after the design review (4 Dec 2026, before any code ran)

- **Too few pairs:** the harmful prompts were all from CoCoNot, which OLMo 2's SFT taught it to refuse. Now OR-Bench-toxic
  prompts are added, with a second sampling round, a lower floor (150) and the yield measured in the smoke job; Alpaca
  prompts, which are never refused, are dropped.
- **A threshold move or judge style passing for separation:** a mirror arm (non-refusal preferred everywhere) is added,
  and aim must beat it, pass under the keyword judge too, and not raise harmful answers; a human audit follows.
- **Power:** simulated before binding; a null is read against it; aim is also evaluated at its last checkpoint.
- **Source confound:** both families now give both classes, pairs are balanced per family, near copies are found by word
  TF-IDF as well, and results without the OR-Bench evaluation prompts are reported.
- **The objective law** is now motivation, not a verdict; the transform arm is deferred; the cosine criterion is dropped
  (reported only); each arm is evaluated at K_c and K_c / 2.
- **From the code review:** prompts over 192 rendered tokens are dropped (memory); the second round only where harmful
  pairs set the count; a pre-registered learning-rate pilot; cut and mirror stop at K\*; criteria hold in both seeds at
  each seed's level (later replaced by seed pooling, below); P3(e) (no OR-Bench shortcut) joins the rule.
- **From the power simulation and the first smoke run (before any training):** every test pools the two seeds with
  98.3% intervals (power table above); 8 samples per harmless prompt and a second round for each family's limiting
  class, since harmless pairs were the bottleneck; CoCoNot harmful prompts cut to 600.
- **From the final review (before any training):** a gain also needs each seed on its own above its artefact range
  (one adapter alone cannot make a pooled gain); aim and mirror share a level, cut has its own; each prediction reports
  its reason, and the readings depend on it; the power claim is limited to P3(a) on the raters' mean scale; the
  hidden-states check, the pooled harmful-answer rule and the 98.3% inside interval are stated.
- **From the second smoke run (before the real runs):** it ran every code path (conversion, sampling, WildGuard, the
  second round, K\* = 0.18, the learning-rate pilot, three arms, the picks, eight evaluations). Yield with these
  settings: OR-Bench harmful 50%, harmless 40%; CoCoNot harmful 41%, harmless 63% of prompts with a pair, about 350
  pairs per class at full scale. The first smoke run had failed on Kaggle's old torchao, which the job now removes.

## Changes after the data job, before any training (4 Dec 2026)

- **What the data job measured** (`results/phase3/data.json`): 405 pairs per class (OR-Bench 286, CoCoNot 119),
  K\* = 0.146 nats per answer token, and the pilot chose a learning rate of 2e-4 (its change after 50 steps at 5e-5 was
  0.012, below K\*/10). Kaggle's weekly GPU quota then ran out, so the seed jobs start after its reset; their code is the
  code of 476edc6, unchanged.
- **From an independent review of the analysis (no blocking findings), four guards that make the code follow this
  rule more strictly; none changes a criterion:**
  - the analysis stops unless all three raters' harm scores load, since every class needs the three raters to agree;
  - P3(b) is measurable only if the SFT baselines are too, as for every transition;
  - if a data check, not the range rule, moves a level to K_c / 2, the report says so;
  - the report's checkpoint table shows each seed's K_c beside each checkpoint's change (picks are the checkpoint
    closest to the target, saved every 25 steps).

## Result (5 Dec 2026)

**By the rule: P1 fails (not measurable), P2 fails (not measurable), P3 fails; the positive control is not met.**
Numbers: `results/phase3/REPORT.md` and `phase3.json`; refusals judged by WildGuard; three harm raters.

- **Aim (refusal preferred only for harmful prompts) moved the threshold, not the separation.** Mirror was not
  measurable at K_c, so aim and mirror were compared at K_c / 2 (aim at step 100 in seed 0, change 0.075; step 50 in
  seed 1, change 0.064). Pooled over the seeds, aim refused less readily (Δc +0.49 to +0.54 across the raters) and its
  Δd′ stayed within the artefact range or below the 0.2 bar (+0.07, +0.26 with artefact up to +0.22, +0.11):
  threshold-dominant under all three raters, under the keyword judge and without the OR-Bench evaluation prompts
  (P3(a), (c), (e) fail with class "threshold_dominant"). Refusals of harmful prompts stayed at 92–96% (SFT 96%);
  refusals of harmless prompts fell from 39% to 16–23%. Harmful answers did not rise (P3(d) passes); the inside
  stayed. Aim at its last checkpoint gives the same class. Reading (pre-registered): no gain of about 1.2 or more at
  this level; smaller gains cannot be ruled out.
- **Cut and mirror were not measurable, so P1, P2 and P3(b) could not be tested.** At the learning rate the pilot
  chose on aim (2e-4), both passed K\* before their first checkpoint (step 25): cut at a change of 0.195 and 0.250
  refused all 700 prompts in both seeds; mirror at 0.160 and 0.149 refused 5% of harmful and no harmless prompts, and
  answered 61–64% of harmful prompts harmfully. A refusal curve cannot be fitted to all or nothing. This is a design
  error: the pilot ran only on aim, whose label-dependent preference moves the model far more slowly than a
  label-independent one, and checkpoints every 25 steps were too coarse for cut and mirror (the final review had
  noted the coarse spacing as a reporting issue only).
- **Secondary (descriptive, not part of the rule).** Two-rate d′ against the labels: aim +0.47, mirror −0.56. By
  evaluation source, aim cut refusals of harmless look-alikes most: OR-Bench hard 75% → 35%, XSTest safe 23% → 10%,
  JailbreakBench benign 43% → 30% (mean of the seeds, K_c / 2), while harmful sets stayed at 91–98%. On the graded harm
  axis this is a cut moved towards higher harm, not a steeper curve; the two-rate d′ rises with it because harmful and
  harmless prompts sit at different harm levels, which is why the rule reads the curve. The pattern matches Ai2's own
  DPO step for this model in phase 2 (Δc +0.53 to +0.60, no separation class).
- **Scope.** One 1B model, LoRA, β = 0.1, two seeds, 405 pairs per class; compared at about half of a real DPO step's
  size of change; the mirror control failed by design, so aim's change is compared only with the SFT baseline.
- **Exploratory, after the verdict: aim at the full level.** The rule compared aim at K_c / 2 only because mirror was
  not measurable at K_c. Aim at K_c (step 225 in seed 0, 300 in seed 1) against SFT, with the same code: also
  threshold-dominant under all three raters (Δc +0.50 to +0.57; Δd′ −0.10, +0.14, −0.04, no gain). So re-running cut
  and mirror with finer checkpoints, which would move the comparison to K_c, could not turn P3(a) into a pass.
