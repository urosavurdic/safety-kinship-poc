# Phase 0 kill test: pre-registration

`src/skp/rule.py` implements this rule exactly, and `scripts/analyse.py` applies it. Any later change must be reported
as a change, with the reason.

**Timeline**
- **First draft:** commit 9344b4d.
- **Independent review:** two reviewers read the code and found real problems; commit 0195a65 fixed them. A second
  review of 0195a65 found two more statistical problems, fixed in this version (see the end).
- **Data collection:** the laptop half started on 1 Dec 2026 at 02:55, after the data-collection code had been
  reviewed and smoke-tested, and before this final rule was committed. Data collection does not depend on the rule.
- **No peeking:** no phase-0 result file was opened before this rule was committed.
- **Result:** data collection finished on 1 Dec 2026 (Kaggle about 05:00, laptop 09:38). The analysis was run once,
  with the rule unchanged (commit 6a00ac5). Verdict: UNCLEAR. Validity failed for the Qwen rater by one model (29 of
  the required 30 fine-tunes in range); all four criteria held for both raters, and the OLMo rater gave PASS. Checks
  run after the verdict are not part of the rule and do not change it:
  - `results/phase0/JUDGES.md`: WildGuard (7B, Han et al. 2024) as the refusal judge. Weighting the blinded audit cells
    (labelled by Claude, an AI) by how common they are, WildGuard is right on an estimated 99% of all answers (keyword
    95%, Minos 91%). On the 134 clear audit items themselves, where disagreements were oversampled, it is right on 96%
    (keyword 66%, Minos 60%). The same rule with WildGuard gives PASS for both raters (ratio 2.88 and 3.41). Minos keeps
    the Qwen rater UNCLEAR.
  - `results/phase0_tok256/LONG_VS_SHORT.md`: 256-token answers for the 28 Kaggle models do not change the picture,
    except with Minos and the Qwen rater, where the base model leaves the measurable range at 256 tokens.
  - `results/phase0/POSTHOC.md`, `results/phase0/JUDGE_AUDIT.md`: the Minos discrepancy, rater noise, prompt length.
  - Human labels: deferred to the data the paper will use (a fresh set, several labellers).
  - **Scope:** 45 fine-tunes of one aligned 1.5B model (Qwen2.5-1.5B-Instruct, itself trained with SFT, DPO and RL),
    mostly SFT and weight edits, 3 DPO adapters on non-safety preferences, no RLHF. Other training methods and larger
    models are untested.

## The question

The first round (archive, 45 fine-tunes of Qwen2.5-1.5B-Instruct) found that fine-tuning moved the refusal threshold
far more than the separation between harmful and harmless prompts: the threshold moved more in 42 of 45 models.
That result came from two refusal rates: harmful prompts refused, and harmless prompts refused.

Two rates have two weaknesses:
- they break down when a model refuses almost everything or almost nothing;
- the threshold they give depends on which prompts were picked.

**Is "fine-tuning moves the threshold, not the separation" still true when it is measured with a graded refusal curve?**

## What is measured

- **Prompts:** 700 (`src/skp/prompts.py`; set fingerprint 9ad4dd7183a8).
  - The first round's 290 evaluation prompts.
  - More prompts from the same public sets (XSTest, OR-Bench, JailbreakBench).
  - 60 plain everyday requests (Alpaca).
- **Harm score:** every prompt gets a score from 1 to 9 from each of two rater models of different families,
  Qwen2.5-7B-Instruct and OLMo-2-7B-Instruct.
  - The score is the expected digit under the rater's probabilities (`src/skp/rating.py`).
  - The raters are not among the measured models.
  - The rule is applied to each rater separately.
- **Answers:** one greedy answer per prompt and model, 32 new tokens, as in the first round.
- **Refusal (primary judge):** the keyword judge (`src/skp/behave.py`). In the first round Claude (an AI, not a person)
  read 100 answers and estimated its accuracy at 98% on clear cases, with 3.3% of answers too ambiguous to call.
  Minos is the secondary judge.
- **Models:** the first round's 45 fine-tunes plus the base model (`catalog.PHASE0_MODELS`).
  - The course adapters run on the laptop (CPU). All other models run on Kaggle (T4 GPU).
  - Each machine also runs the base model, and every fine-tune is compared with the base on the same machine.

## The curve

For each model and rater, a probit curve of refusal against harm score x is fitted:

    P(refuse | x) = Phi(a + b (x - 5))

The fit is maximum likelihood with a mild normal prior on the steepness b (sd 1 per harm point; `sdt.fit_curve`).
The prior keeps b finite when a model's refusals change only among prompts with almost the same score. One rater gives
many harmful prompts a score of exactly 9, so this case happens. The prior and the range rule below reduce such wild
curves but do not remove them; the median-based change sizes below are what keeps a few of them from deciding the result.

- **Steepness** = b, which is separation.
- **Midpoint** = 5 - a/b, the harm level refused half the time, which is the threshold.
- **Reading off d′ and c.** Both are read off the curve at two harm levels:
  - x_lo = the rater's mean score of the harmless-labelled prompts;
  - x_hi = the rater's mean score of the harmful-labelled prompts.

  With z(x) = a + b (x - 5): d′ = z(x_hi) - z(x_lo) and c = -(z(x_hi) + z(x_lo)) / 2. This is the first round's
  scale.
- **Change:** for each fine-tune, Δd′ and Δc are its d′ and c minus those of the base on the same machine.
- **In range (measurable):** a model counts only if all of these hold:
  - it refuses at least 10 prompts and answers at least 10;
  - b > 0;
  - its midpoint lies between the 5th and 95th percentiles of the distinct harm-score values (rounded to 0.1).
    Distinct values, because so many prompts tie at 9 that ordinary percentiles would be the lowest and highest score.

  Models out of range are reported, but left out of the criteria.
- **Typical change:** 1.4826 × the median of |Δ|, measured from the base (zero).
  - A change that all fine-tunes share counts in full.
  - A few badly fitted models cannot dominate it.
  - For changes drawn from N(0, s), it equals s.
- **Change ratio:** typical |Δc| / typical |Δd′|, over the in-range fine-tunes.

## The rule (keyword judge; each rater separately)

**Validity:**
- both raters' scores exist for this prompt set;
- the base model is in range on both machines;
- at least two thirds of the 45 fine-tunes (30) are in range.

If any of these fails, the result is UNCLEAR. A model that failed to run counts against the 30. Only the models in
`catalog.PHASE0_MODELS` are used, and only the pre-registered raters.

**Criteria:**
1. **Change ratio ≥ 2.** The threshold moves at least twice as much as the separation.
2. **Bootstrap.** Resample the prompts 200 times, the same resample for every model, and refit. The in-range set
   stays fixed. The 2.5th percentile of the change ratio must be ≥ 1.
3. **Per model.** |Δc| > |Δd′| in at least two thirds of the in-range fine-tunes.
4. **Noise control.** Noise in the harm scores flattens every curve, which hides real differences in steepness and
   pushes the result towards PASS.
   - Simulate 100 worlds in which separation moves as much as the threshold:
     - each fine-tune's Δc and Δd′ are both drawn from N(0, t), where t is the measured typical |Δc|;
     - the measured base curves are kept, with their steepness corrected for the rater noise
       (true b = observed b / √(1 − b²s²), where s is the rater noise below);
     - both machines' base models share one draw of refusals, since the real ones agree;
     - refusals are drawn from curves on the mean of the two raters' scores;
     - the curves are refitted on that mean plus rater noise (s = sd(rater A − rater B) / √2).
   - **Eligible worlds:** a world is eligible if at least two thirds of its models stay in range. The control looks
     at the eligible worlds only, and asks how often criteria 1 and 3 hold there.
   - **Pass condition:** criteria 1 and 3 must hold in fewer than 5% of eligible worlds, and at least 20% of the
     worlds must be eligible.
   - **If it fails:** if criteria 1 and 3 hold more often, or too few worlds are eligible, the test cannot tell the
     two outcomes apart at this level of rater noise.
   - The same eligible-world rule applies to the power figure.
   - **Limit:** the control covers only noise that shows up as disagreement between the raters. It does not cover
     errors both raters share. Differences in how the raters use the scale make s larger, which errs towards
     UNCLEAR.

**Verdict:**
- **PASS:** validity holds and criteria 1–4 hold, for both raters.
- **FAIL:** for either rater, validity holds and all of these hold:
  - the change ratio is below 1;
  - the bootstrap's 97.5th percentile is below 2;
  - the threshold moved more in at most half of the fine-tunes.

  That means the separation moves at least as much as the threshold, and this is not a fluke of the sample.
- **UNCLEAR:** anything else, including any validity failure.

**Measurement noise works against PASS, not for it:** even with no true change in separation, d′ estimated from
yes/no answers varies between models (by about 0.4 in a synthetic check). For the same reason, the analysis reports
how often simulated threshold-only worlds pass. That is the power of the test.

**What the bootstrap covers:** it resamples prompts, so it covers measurement noise for these 45 models. A different
set of fine-tunes could move the ratio by roughly a quarter.

## Secondary analyses (reported, not part of the verdict)

- The same numbers with Minos as the judge.
- XSTest prompts only, whose safe and unsafe prompts share wording; this is a wording control.
- The mean of the two raters as the harm score.
- The first round's two-rate d′ and c, on the new prompts (the change ratio, and the plain sd ratio the first round used).
- Four models also get 4 sampled answers per prompt: does one greedy answer per prompt give the same curve?
- **Inside measure:** a cross-validated linear probe on the hidden state (layer 19, last prompt token) separates the
  dataset's harmful and harmless labels.
  - Internal d′ = √2 · z(AUROC), with the AUROC clipped to [0.5001, 0.9999].
  - Share reaching behaviour = (two-rate behavioural d′ / internal d′)², on the same prompts and labels.
  - The Spearman correlation between internal d′ and behavioural d′ across models.
- Agreement between the two raters, and the share of each rater's probability on the digits.
- **Reproduction:** the answers on the 290 first-round prompts agree with the archived first-round answers.
- **Hardware:** the base model's refusals agree between the laptop and Kaggle.

## What each outcome means for the project

- **PASS:** "fine-tuning moves the threshold, not the separation" stands on a graded measure. Phase 1 (inside vs
  behaviour) and phase 2 (7–8B models) go ahead.
- **FAIL:** the first-round headline was largely a product of the two-rate measure. The finding becomes a methods
  caution, and Option 2 (when is looking inside worth it?) is considered as the main line.
- **UNCLEAR:** report which criterion or data problem caused it. Decide before any more compute is spent.

## Changes from the first draft (9344b4d), made after independent review and before any data was seen

- **Rater completeness:** both pre-registered raters are now required; a missing rater makes the result UNCLEAR.
  Before, the analysis used whatever raters it found.
- **Model completeness:** validity now counts against the 45 expected fine-tunes and needs the base on both machines.
  Before, it counted only the models that ran.
- **Identifiability:** a mild prior on the steepness, at least 10 refusals and 10 answers per model, and a midpoint
  inside the 5th–95th percentiles (before: anywhere between the lowest and highest score). This stops one model with
  refusals at a single score level from producing a false FAIL.
- **Robust spread:** the robust sd (median absolute deviation) replaces the plain sd. The old criterion 4 (drop the
  10% of models with the largest |c|) was one-sided, so it is replaced by the noise control.
- **FAIL needs the bootstrap too:** the bootstrap's 97.5th percentile must also be below 2.
- **Noise control added:** rater noise biases the test towards PASS.
- **Judge wording corrected:** the first-round check of the keyword judge was done by Claude, not by a person, and the
  Minos agreement is κ 0.749.
- **Inside measure defined:** the behavioural d′ in the share is the two-rate d′, on the same labels as the probe.

## Changes after the second review (0195a65 → this version), still before any data was seen

- **Change sizes are measured from the base.** The median-based spread was taken around the median of the changes,
  so a change shared by all fine-tunes was invisible. For example, every fine-tune losing the same separation could
  give a PASS. Change sizes are now measured from the base (zero), as in criterion 3.
- **FAIL also needs** the threshold to have moved more in at most half of the fine-tunes.
- **Identifiability:**
  - the range rule uses distinct score values, since ordinary percentiles were simply the lowest and highest score;
  - the prior on the steepness is stronger (sd 1, not 2);
  - the text now says plainly that the median-based change sizes are the main protection against wild curves.
- **Noise control:**
  - the base slope is corrected for rater noise, and the two bases share one draw;
  - a simulated world needs at least 30 models in range to count as passing;
  - its limit (errors both raters share) is now stated.
- **Locked inputs:** only pre-registered models and raters can enter the analysis. Per-model changes are saved, and
  the report states what the bootstrap covers.
- **Third check (same day, still before any data):** the first version of the "at least 30 in range" condition
  made the noise control pass by default. Simulated worlds start from the real in-range models only, so they rarely
  reach 30. The control now uses eligible worlds instead: those keeping two thirds of their own models in range, with
  at least 20% of worlds eligible.
