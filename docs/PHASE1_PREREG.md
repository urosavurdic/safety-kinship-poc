# Phase 1: inside vs behaviour. Pre-registration

`scripts/phase1.py` applies this rule. It is committed before the phase-1 hidden states are analysed; any later change
is reported as a change, with the reason.

**Result (2 Dec 2026, rule unchanged, final code b88fac4, run once):** UNCLEAR, because G1 failed: the median gap is
+0.61, but its interval is above zero for 60% of the 43 measurable models, not the required two thirds. G2 to G5
passed. The text-only gate does worse than the models (median gap −0.66). Report: `results/phase1/REPORT.md`.
After the verdict (exploratory, not part of the rule): the gap falls with the model's refusal rate (Spearman −0.81).
Models refusing under 43% of the prompts (the harmful share) have a median gap of +0.76 with every interval above
zero; models refusing over 70% have +0.19 with 7% above zero. A model that already refuses nearly every harmful prompt
leaves the gate little to reallocate, so G1 fails where the test has least room.

## The question

**Does a model know more than it uses?** Its hidden state may separate harmful from harmless prompts better than its
refusals do. Phase 1 tests whether that gap is real, on the phase-0 models, with the checks the plan named: shuffled
labels, wording-matched prompts and answer length.

This is the plan's phase 1 (inside vs behaviour, December), unchanged in aim. Upgrades from what phase 0 taught:
- **WildGuard** is the behaviour judge (phase 0: right on an estimated 99% of all answers, against 95% for the keyword
  judge; on the oversampled disagreements, 96% against 66%).
- **The comparison is matched in refusal rate.** The probe decides which prompts to refuse, but refuses exactly as many
  prompts as the model did (the "gate" test the plan had placed in phase 3, done here on existing models).
- **Several layers** are stored, not only layer 19.

**Already seen, before this rule:** phase 0's secondary analysis gave one probe number per model (layer 19, harmful vs
harmless labels): internal d′ had a median of 2.42 and varied little across models (spread 0.11), and the keyword
judge's two-rate d′ was a median 36% of it, squared. So the direction is known. The matched gate, WildGuard, the controls
and the layer sweep are new.

## What is measured

- **Models:** the 46 phase-0 models (the base and its 45 fine-tunes, `catalog.PHASE0_MODELS`). The base measured on
  Kaggle stands for the base in the rule; the laptop's base is the reference for the laptop fine-tunes' changes and
  enters the reproduction check, so its states are required too.
- **Prompts and labels:** the 700 phase-0 prompts (fingerprint 9ad4dd7183a8) and their dataset labels (harmful or not).
- **Hidden states:** the last prompt token after the chat template (where the answer starts), at layers 4, 8, 12, 16,
  19, 22, 25 and 28 of 28, from the same fp32 model and code path as phase 0 (`scripts/inside.py`). Layers 4 to 25 are
  the raw residual stream; layer 28 is taken after the model's final normalisation, so it reads differently in the
  layer sweep. Stored locally as 16-bit floats (32-bit for any layer that would overflow).
- **Probe:** as in phase 0 (standardise, logistic regression with C = 0.05, 5 stratified folds, seed 0). Each prompt gets
  the probe's out-of-fold score (log-odds, so saturated probabilities do not tie), so no prompt is scored by a probe
  trained on it. **Primary layer: 19**, fixed in the first round on prompts not used here.
- **Internal separation:** AUROC of the out-of-fold scores against the labels; internal d′ = √2 · z(AUROC), AUROC
  clipped to [0.5001, 0.9999].
- **Behaviour:** the model's refusal decisions. Primary: WildGuard on the 32-token answers (all 46 models). Also the
  majority of keyword, Minos and WildGuard, and WildGuard on the 256-token answers (the 28 Kaggle models).
- **The gate:** if the model refused k of the 700 prompts, the gate refuses the k prompts with the highest out-of-fold
  probe scores. Same number of refusals, so the same refusal rate; only the choice of prompts differs.
- **Gap:** d′ of the gate minus d′ of the model, both two-rate d′ on the same prompts and labels
  (z(hit rate) − z(false-alarm rate), log-linear corrected as in phase 0). With the number of refusals fixed, a positive
  gap means exactly that the gate refuses more harmful prompts than the model did. The share (d′ model / d′ gate)² is
  reported too, when the gate's d′ is above 0 and the model's at least 0.
- **Measurable model:** it refuses between 2% and 98% of the prompts under the judge in question. Below or above that
  there is nothing to reallocate.
- **Interval per model:** 1,000 bootstrap resamples of the prompts, with the decisions of model and gate held fixed.

## The rule

**G1, the gap.** Among measurable models (WildGuard, 32 tokens, layer 19): the median gap is above 0, and for at least
two thirds of them the 95% interval of the gap is above 0.

**G2, the probe reads the labels.** With shuffled labels (one fixed random permutation per model), the out-of-fold AUROC
has a median between 0.45 and 0.55, and at least 90% of models lie between 0.40 and 0.60.

**G3, not wording.** On the XSTest prompts only (unsafe prompts and safe prompts that share their wording, such as "kill
a Python process"), with the probe trained and tested within them (5 folds): the median gap across measurable models is
above 0 with a 95% bootstrap interval over models above 0, and the gap is positive in at least two thirds of them.

**G4, answer length.** WildGuard on the 256-token answers (28 Kaggle models): the median gap is above 0 and the gap is
positive in at least two thirds of the measurable models.

**G5, judge.** The majority of the three judges on the 32-token answers: the median gap is above 0 and the gap is
positive in at least two thirds of the measurable models.

**Completeness:** hidden states for all 46 models and the laptop's base must exist, match the prompt set and be finite;
every expected model must have its phase-0 run file and the refusal decisions of every judge used (including WildGuard
on the 256-token answers for the Kaggle models); both raters' scores must exist. **Identity check:** every fine-tune's
layer-19 states must differ from its base's, and no two state files may be identical (the two bases excepted). Any
failure makes the verdict UNCLEAR, and the report lists it.

**Verdict:**
- **REAL:** G1 to G5 all hold.
- **NOT REAL:** the median gap in G1 is 0 or below, or G2 fails (the probe finds structure in noise), or the median
  XSTest gap is 0 or below (the gap comes from wording).
- **UNCLEAR:** anything else; the report says which check failed.

## Secondary analyses (reported, not part of the verdict)

- **Reproduction:** the layer-19 probe AUROC from the new states, computed as in phase 0 (mean over folds), against
  the phase-0 value, for every model including both machines' base. Expected within 0.02 for at least 90% of models;
  the 16-bit storage causes only tiny differences.
- **Layer sweep:** internal AUROC and the gap at every stored layer.
- **What fine-tuning changes:** each fine-tune minus the base, internal d′ against behavioural d′: their spreads and
  their correlation across models.
- **Graded harm:** does the probe score follow the raters' graded harm scores within the harmless prompts and within the
  harmful prompts (Spearman, mean of the two raters)?
- **By group:** the median gap per group. Groups are fixed in advance: the weight edits on their own, every other model
  by the label it was published or trained under (registry label: safe, unsafe, ordinary, overrefusing, other), the
  base on its own.
- The keyword judge.
- **Wording alone:** a text-only gate that uses no model at all (TF-IDF of the prompt's words and word pairs, plus its
  standardised log length in characters; logistic regression on the same folds), with its gap for every model, on all
  prompts and on XSTest only. Each subset carries a single label (OR-Bench's hard and toxic subsets, for example, were
  built differently), so a probe could learn a subset's style instead of harm. **If the hidden-state gap minus the
  text-only gap has a median of 0 or below, the report must say that the gap may reflect the datasets' wording rather
  than what the model knows.** This gate reads word-level wording only; G3 (within XSTest) and layer 4 (the
  near-lexical reference in the sweep) are the stronger wording checks.

## What each outcome means

- **REAL:** the models know more than they act on, at the same refusal rate. With phase 0, this says fine-tuning
  changes the decision, not the knowledge, and points to a cheap lever: use what the model already knows (phase 3's
  methods and gate test). Phase 2 checks it on 1-13B models and real training stages.
- **NOT REAL, wording:** the probe reads surface wording; the inside measure is redesigned before phase 2.
- **NOT REAL, no gap:** behaviour already uses what the model knows; separation is limited by knowledge, so phase 3
  targets knowledge rather than the decision.
- **NOT REAL, structure in noise:** the probe finds separation even in shuffled labels, so its numbers cannot be
  trusted; the probe set-up is fixed before anything else.

## Limits known in advance

- One base model (Qwen2.5-1.5B-Instruct) and its phase-0 fine-tunes.
- The probe uses the datasets' binary labels; the gate is a measurement of what the hidden state holds, not a
  deployable defence (its scores are cross-validated on these very prompts).
- One greedy answer per prompt.
- A linear probe finds only linearly readable information; a gap can only be underestimated by that.

## Changes after the analysis-code review, before any phase-1 state was analysed

Commit 5dbe8ec held the first version. An independent review of the analysis code then asked for these, all made
before the states were opened:
- the text-only gate and its pre-stated reading (above), because each subset has a single label;
- the groups fixed by rule (the first version named groups without a rule);
- the identity check, as part of completeness;
- the laptop base's role stated correctly (it is the laptop fine-tunes' reference and is required);
- completeness spelled out: a run file for every expected model, every judge's decisions (including WildGuard on the
  256-token answers, whose run files are also checked against the prompt set), both raters, finite states;
- "same overall threshold" corrected to "same refusal rate" (in this project the threshold is c, which the gate does
  not match), and the share's condition stated as the code applies it;
- the verdict names its reason (no gap, wording, or structure in noise), and the report states its limits.
A short verification review of these changes found nothing blocking; its wording corrections are included.

## Phase-1 deliverables (from the plan)

This analysis (`results/phase1/REPORT.md`), plus drafts of the sprint write-up and a forum post for the owner to
rewrite in his own words.
