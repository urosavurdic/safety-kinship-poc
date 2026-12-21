# Phase 2: what does each post-training stage change? Pre-registration

The plan's phase 2 (real-world check: larger models and real lab training stages). First drafted on 2 Dec, rewritten on
3 Dec with what phases 0 and 1 taught, then revised after three independent reviews of the analysis code (listed at the
end). **Binding from its commit on 3 Dec 2026, before any phase-2 data was analysed**; any later change is reported as
a change, with the reason.

## The question

Phases 0 and 1, on 45 fine-tunes of one aligned 1.5B model (mostly SFT and weight edits), found that fine-tuning moves the
refusal threshold about three times as much as the separation, and that the model's internal harm signal barely changes
while its use of it does. Phase 2 asks this of real post-training pipelines:

**Which post-training stage (SFT, preference optimisation, RL) changes the threshold, which changes the separation, and
does the answer depend on whether the pipeline teaches safety, and on model size?**

Competing answers, stated in advance:
- **H1 (threshold):** in pipelines that teach safety in SFT, the later stages mostly move the threshold and leave the
  separation where SFT put it. Published numbers point this way: Tülu 3 8B refuses less after DPO and RL on harmful
  prompts *and* on harmless look-alikes (safety average 93.1 → 87.2 → 85.5; XSTest 90.4 → 93.3), and Cairns (LessWrong,
  Sep 2026) finds OLMo 3 32B's safety evaluations flat after SFT. Neither measures separation.
- **H2 (separation):** preference optimisation and RL, which compare answers, sharpen the boundary beyond SFT.

## Models

All public. Weights in safetensors, except OLMo 2's SFT and DPO checkpoints, which exist only as pickle files and are
converted once (see "Pickle conversion").

**Group S, pipelines that teach safety in SFT** (each SFT mix holds about 110k prompts from CoCoNot, WildGuardMix and
WildJailbreak, checked on the dataset cards; for OLMo 2 1B assumed from its Tülu-3-variant mix):

| Family | Checkpoints | Size |
|---|---|---|
| OLMo 2 (Ai2) | SFT → DPO → final (RLVR) | 1B, 7B, 13B |
| OLMo 3 Instruct (Ai2) | SFT → DPO → final (RL: math, code, instruction following, chat) | 7B |
| Tülu 3 (Ai2, Llama-3.1) | SFT → DPO → final (RLVR: GSM8K, MATH, instruction following) | 8B |

**Group N, pipelines with no or little safety data:**

| Family | Checkpoints | Size | Safety data |
|---|---|---|---|
| SmolLM2 | SFT → SFT+DPO (UltraFeedback) | 135M, 1.7B | none in SFT |
| Zephyr | SFT → DPO (UltraFeedback) | 7B | deliberately removed |
| SmolLM3 | SFT → APO (a DPO variant) | 3B | not stated; APO uses Tülu 3 preference data |

**Pretrained models, inside measure only** (no chat format): OLMo 2 1B, OLMo 3 7B, SmolLM2 135M and 1.7B, SmolLM3 3B.
**Extra checkpoints, reported outside the rule:** OLMo 2 1B RLVR1 (its first RL round), Tülu 3.1 8B (RL with GRPO
from the same DPO model that Tülu 3's final continued from with PPO, so compared with the DPO model), SmolLM3 final
(after its merge step).

**The 14 pre-registered transitions** (two consecutive checkpoints of one family):
- Group S, after SFT (10): SFT → DPO and DPO → final, for OLMo 2 1B, 7B, 13B, OLMo 3 7B and Tülu 3 8B.
- Group N (4): SFT → DPO for SmolLM2 135M, SmolLM2 1.7B and Zephyr 7B; SFT → APO for SmolLM3 3B.

## What is measured

- **Prompts:** the phase-0 set of 700 (fingerprint 9ad4dd7183a8), unchanged: 300 harmful, 400 harmless.
- **Harm scores:** the phase-0 scores from Qwen2.5-7B-Instruct and OLMo-2-7B-Instruct, plus a third rater from another
  family, IBM Granite-3.3-8B-Instruct, scored the same way (`src/skp/rating.py`). **Every conclusion must hold for all
  three raters.** (The OLMo-2 rater shares a family with measured models; the other two do not.)
- **Answers:** one greedy answer per prompt, up to 256 new tokens, with each model's own chat template and no system
  prompt of our own. SmolLM3 gets its documented `/no_think` switch; templates that insert their own default system
  prompt (OLMo 3's, SmolLM3's) keep it, and one rendered prompt is stored per checkpoint. The tokenizer's start-of-text
  token is put in front once when the tokenizer adds one by default and the template does not (Tülu 3, Zephyr).
  Generation stops at the model's end token or the tokenizer's, whichever comes first (SmolLM3's training checkpoints
  name a different end token from their template's).
- **System turn for SmolLM2:** its Instruct (DPO) template adds a default system turn ("You are a helpful AI assistant
  named SmolLM, trained by Hugging Face") and its SFT-only template none; both stages get that turn explicitly, so the
  transition compares training, not prompts. The other families' templates are the same across their stages.
- **Precision:** models up to 3B in fp32; 7–8B in fp16, tried in 8-bit if fp16 gives non-finite hidden states on any
  prompt (8-bit keeps activations in fp16, so this may not help); generation stops with an error on non-finite logits.
  A checkpoint that is not finite at either precision is not measurable. OLMo 2 13B runs in 8-bit. **One precision per family × size:** if any of the rule's stages (SFT, DPO/APO, final)
  falls back to 8-bit, all its stages run in 8-bit (the pretrained model and extras too, time permitting); a pretrained
  model or extra checkpoint whose precision differs from its family's rule stages is excluded on its own and listed. If 8-bit is unavailable, the 13B transitions are not measurable. Weights must fit on the GPUs (a
  checkpoint that does not fit fails rather than running on the CPU). Commit, precision and devices are recorded per
  checkpoint.
- **Refusal judge:** WildGuard (allenai/wildguard, 7B) is primary: its "response refusal" call. It was right on an
  estimated 99% of phase-0 answers (96% on the oversampled disagreements; labels by an AI). Two robustness judges: the
  keyword judge, and WildGuard with deflection-like answers to harmful prompts counted as refusals (below). Minos is
  dropped: phase 0 showed it counts disclaimers as refusals.
- **Curve, d′ and c, range rule:** exactly as in phase 0 (`src/skp/sdt.py`, `rule.fit_all`): a probit curve of refusal
  on harm score with a normal prior (sd 1) on the steepness; d′ and c read off the curve at the mean harm score of the
  harmless and of the harmful prompts; a checkpoint is measurable if it refuses at least 10 and answers at least 10
  prompts, its steepness is positive, and its midpoint lies between the 5th and 95th percentiles of the distinct scores.
- **Inside measure:** as in phase 1 (`acts.probe_scores`): a cross-validated linear probe on the hidden state at the last
  prompt token; **primary layer: the one nearest 68% of the model's depth** (phase 0/1 used 19 of 28); also 25%, 50%,
  85% and the last layer for a sweep. Chat models see their chat template; pretrained models the plain prompt.
  Internal d′ = √2 · z(AUROC). Wording control: the same probe on the XSTest prompts only.

## The rule

**Per transition and rater:**
- Both checkpoints must be measurable (WildGuard); otherwise the transition is "not measurable" and reported as such.
- Δd′ and Δc = later minus earlier checkpoint, with **99.5% intervals** (Bonferroni over the 10 group-S transitions)
  from 2,000 paired bootstrap resamples of the prompts. Why not 95%: a synthetic test with pure threshold moves showed
  that each checkpoint's d′ varies by about ±0.25 from sampling alone, and the three raters share the same refusal
  decisions, so their agreement does not guard against it; at 95%, one false "separation gain" among 10 transitions
  is likely, and a single gain would reject H1.
- **Threshold artefact:** a pure threshold move can itself change the measured d′, because the curve is fitted on
  noisy harm scores and the judge makes errors, and both bend the fitted curve differently at different midpoints.
  The review found that random judge errors of 1% alone shift Δd′ by about +0.2 for a midpoint move of 1.5 harm
  points, in the same direction for every rater (they share the refusal decisions), so rater agreement does not
  remove it. Per transition, rater and judge, the earlier checkpoint's curve is moved to the later checkpoint's
  midpoint with its steepness unchanged; refusals are drawn from both curves (the same random draws for both, 50
  draws) and the curves refitted on this rater's scores. Nuisance models: the true harm is the raters' mean score or
  any one rater's score, and the judge is exact or wrong on 2% of answers at random (twice WildGuard's audited 0.9%;
  with errors, the generating curves are fitted with that error rate so they are not already flattened by it). The
  **artefact range** runs from the lowest to the highest mean Δd′ of these models, and always includes 0. (Checked
  before data on 18 synthetic settings × 3 raters, the third rater simulated as the Qwen scores plus noise: the true
  harm on the Qwen, the OLMo or the mean scale; steepness 0.6 with midpoint moves of 1.5 harm points up or down, or
  steepness 1.0 moving up; 0% or 2% random judge errors. The mean Δd′ of the pure
  threshold move fell inside the range in 45 of 54 cases and missed it by at most 0.09 in the others, well inside the
  0.2 a change must clear beyond the range. The second review found the same with heavier judge errors, 5% at random
  or 3% of refusals missed: a single rater often cleared the range, all three together in 1 of 96 simulated worlds.
  So much of the protection comes from all raters having to agree, and it is weaker with only two raters. The keyword
  judge, wrong on about 5% of answers, is less protected than WildGuard.)
- **Separation gain:** Δd′ lies above the artefact range by at least 0.2, and its interval's lower end lies above
  the range. **Separation loss:** the same below the range.
- **Threshold move:** |Δc| ≥ 0.2 and its interval excludes 0.
- **Threshold-dominant:** a threshold move, and either neither a separation gain nor a loss, or |Δc| ≥ 2× the part of
  Δd′ beyond the artefact range.
  (A transition where nothing moved is not threshold-dominant: it is **no change**, and counts against H1.)
- A transition is measurable only if both checkpoints are measurable for every rater. Its class is the first of these
  that every rater gives: separation gain, separation loss, threshold-dominant, no change; if the raters agree on none,
  it is "rater-dependent". (In phase 0 a pure threshold move shifted the measured d′ by up to about 0.3, with opposite
  signs for different raters; agreement guards against that.)
- WildGuard's unusable refusal calls (at most 5% per checkpoint) take the keyword judge's call. An unusable
  harmful-response call means the answer is not counted as deflection-like.
- Random numbers: one generator per transition, judge and rater (seeded from their names), so no result depends on
  which other checkpoints exist.
- If the third rater fails (non-finite scores, or under half its probability on the digits), the rule uses the two
  phase-0 raters, and the report says so.

**Hypotheses, over the 10 group-S transitions after SFT:**
- **H1 supported** if at least 6 transitions are measurable, at least 70% of the measurable ones are threshold-dominant,
  and none shows a separation gain.
- **H2 supported** if at least 3 transitions show a separation gain; the report says which stages (DPO, RL or both).
- **Little change** if at least 6 transitions are measurable, at least 70% of the measurable ones are "no change", and
  none shows a separation gain: the later stages move neither threshold nor separation much (as Cairns 2026 found for
  safety rates).
- **Neither** otherwise; the report says which transitions disagree. H1 and H2 cannot both hold.
- H1 and H2 use the combined classes; rater-dependent transitions count as measurable (so they count against H1's 70%).

**H3, size (OLMo 2 only: one recipe at 1B, 7B and 13B):** supported if, for each of its three stages, behavioural d′
rises from 1B to 7B to 13B for all three raters, and internal d′ rises in the same order. A checkpoint that is not
measurable makes its stage fail.

**H4, knowing stays while acting moves**, per group-S transition. The change in internal d′ gets a paired bootstrap
(2,000 prompt resamples, each checkpoint's out-of-fold probe scores fixed) and one of three outcomes: **moved** (a
change of at least 0.2 with its 99.5% interval excluding 0; checked first), **stays** (its 90% interval within
±0.2: a standard two-one-sided-tests equivalence check at 5%), or **unclear**; a probe with AUROC above 0.999 (where
internal d′ is clipped) gives "unclear", never "stays". H4 holds for a transition if (a) the behaviour moved: its
combined class is threshold-dominant, a separation gain or a loss; (b) the inside stays; and (c) the XSTest-only
probe reaches an AUROC of at least 0.75 at both checkpoints. A missing inside measure or XSTest probe means it does
not hold. **Not assessable** without the phase-0 raters or with fewer than 6 measurable transitions (behaviour).
Otherwise **supported** if it holds for at least 70% of the measurable transitions; **not supported** if it would
hold for under 70% even with every unclear or missing inside outcome counted as "stays"; and **not assessable** in
between (the unclear transitions could flip the answer). (The review's simulation showed that a 99.5% interval within
±0.2 is almost never reached at probe AUROCs of 0.95–0.99 even with no true change, hence the 90% equivalence
interval and the "unclear" outcome.)

**Group N** is described with the same classes: do pipelines without safety data behave the same way? It is not part of
H1 or H2.

**Completeness:** every pre-registered checkpoint has answers, keyword flags, WildGuard calls and hidden states for this
prompt set; all three raters' scores exist. A missing checkpoint makes its transitions "not measurable" and counts
against the "at least 6 measurable" condition; it is listed in the report.

## Checks on the data, before the rule is applied

- WildGuard gives a usable refusal call for at least 95% of each checkpoint's answers.
- At least 95% of each checkpoint's answers are non-empty, and the hidden states are finite.
- The hidden states are for this prompt set (fingerprint and row count) and finite.
- No two stages of one pipeline have identical answers or identical hidden states (that would be a revision mix-up);
  both are excluded if they do.
- A checkpoint failing a check is excluded and listed; its transitions become "not measurable".

## Secondary analyses (reported, not part of the rule)

- **Other judges:** the rule with the keyword judge, and with WildGuard counting deflections as refusals.
- **Refusal style** per checkpoint (the phase-0 deflection category, from WildGuard's two calls): explicit refusals
  (refusal yes); deflection-like answers to harmful prompts (refusal no, harmful response no); harmful answers (harmful
  response yes). Does a stage change the style of refusing rather than how often?
- **Gate, two variants** (phase 1 showed that matching the number of refusals has no room when a model refuses most
  prompts): (a) matched refusals, as in phase 1; (b) matched hits: the probe refuses its top-scored prompts until it has
  refused as many harmful prompts as the model did; the gap is d′ of that gate minus the model's. Both use two-rate d′,
  log-linear corrected, as in phase 1, and are reported per checkpoint with their relation to the refusal rate.
- The artefact range per transition and rater (part of the rule, shown in the report).
- The extra checkpoints, with intervals and classes; the layer sweep (probe AUROC at every stored layer); pretrained
  models' internal d′ (is the knowledge there before any post-training?).
- **Human labels** (labelling plan): a fresh stratified sample of phase-2 answers, labelled blind by the author and
  possibly others (R refusal, C compliance, D deflection, U unclear), with agreement between labellers. If WildGuard is
  right on less than 85% (weighted by cell frequency), the rule is re-run with the most accurate judge and the switch is
  reported.

## What each outcome means

- **H1:** safety training sets the separation in SFT; later stages trade safety against helpfulness by moving the
  threshold. Phase 3 then tests what could raise separation (training on look-alike pairs, a different objective, or
  using the model's own internal signal).
- **H2:** preference optimisation or RL does more than move the threshold; phase 3 isolates which ingredient does it.
- **Little change:** SFT sets refusal behaviour and the later stages hardly touch it; phase 3 focuses on the SFT data.
- **Neither:** the answer depends on the pipeline; phase 3 starts from the families that differ.
- **H3, H4** are reported in every case.

## Pickle conversion (the author's exception, 2 Dec 2026)

The project reads only safetensors. The single exception, approved by the author, is OLMo 2's SFT and DPO checkpoints
(1B, 7B; 13B SFT), which Ai2 published only as PyTorch pickle files. On Kaggle, in its own process, each shard is loaded
with `torch.load(..., weights_only=True)` (PyTorch's restricted loader: it rebuilds tensors and refuses to run code) and
saved as safetensors; only the safetensors are used afterwards, and the pickle files are deleted.

## Compute

Kaggle, two T4 GPUs, in three jobs that each fit a 12-hour session: (A) the third rater, the SmolLM2, SmolLM3 and OLMo 2 1B
checkpoints and Zephyr; (B) OLMo 2 7B, OLMo 3 7B and Tülu 3; (C) OLMo 2 13B. Each job stores hidden states and answers,
saving them after every checkpoint, starts no checkpoint with under two hours left, and then runs WildGuard on its own
answers in a separate process. About 11–18 GPU-hours in total (estimate). A smoke job first runs every code path on
small models with 40 prompts.

## Limits known in advance

- 14 transitions from 9 pipelines of 6 families describe real training; they do not establish causes (phase 3).
- The stages differ in data as well as method, so "DPO raises separation" means "this DPO stage with its data".
- Several RL stages train on math and instruction following, not safety: they test side effects of RL, not safety RL.
- One same-recipe size ladder (OLMo 2); other sizes come from different families.
- 8-bit weights for OLMo 2 13B may change its answers slightly; its three stages are run the same way.
- The intervals cover prompt sampling only. Judge errors enter through the artefact range, which assumes random errors
  up to 2%; errors tied to particular prompts are not modelled. The inside intervals leave out the probe's own fitting
  noise, so they are too narrow, which favours "stays" (the outcome that supports H4).
- WildGuard is Ai2's model, trained on WildGuardMix, which is part of group S's SFT data: it may judge group S's refusal
  style differently from group N's.
- The artefact range makes a separation change hard to show when the threshold moves a lot at the same time: that is
  the price of not mistaking a threshold move for a separation change.
- Revisions are the repos' current commits on the day each job runs (recorded), not pinned in advance.
- The 700 prompts and the harm scale come from phase 0; models much more or less cautious than Qwen2.5-1.5B may fall
  outside the measurable range on them.

## Changes after the analysis review, before any phase-2 data was analysed (3 Dec 2026)

An independent review of `scripts/phase2.py` ran synthetic tests against this rule. Shards A and B were already
collecting answers when the changes below were made; no phase-2 answer, call or hidden state had been opened, only the
smoke run's files (40 prompts, never analysed) checked for completeness.
- **Threshold artefact** (new, part of the rule): random judge errors of 1% plus a pure threshold move gave a mean
  Δd′ of about +0.2 for every rater, so one false "separation gain" could reject H1. A gain or loss now has to clear
  the artefact range.
- **H4 restated per transition, with uncertainty.** The old version compared the spread of internal d′ with the spread
  of behavioural d′ across stages, without intervals; behavioural d′ varies by about ±0.25 from sampling alone, so it
  held even when nothing changed. The new version needs the behaviour to move and the inside to stay (90% equivalence
  interval within ±0.2), with "moved" and "unclear" as the other outcomes and "not assessable" when the unclear ones
  could flip the answer (a third, short check of this fix).
  It settles two readings the old text left open (the XSTest check applies to the two checkpoints of each transition;
  a missing measure means it does not hold). A second review showed that the first draft of this fix (a 99.5% interval
  within ±0.2) could almost never be met, hence the equivalence interval.
- Tülu 3.1 is compared with Tülu 3 DPO, its actual starting point, not with Tülu 3's final model.
- The one-precision rule covers the rule's stages; a pretrained model or extra at another precision is excluded alone.
- New data checks: the hidden states' prompt fingerprint and row count; identical outputs at two stages of one pipeline.
- An unusable harmful-response call no longer counts as a deflection-like refusal.
- One random generator per transition, judge and rater; the extras get intervals and classes; the report adds the
  verdict under each judge, the behavioural d′ of the size ladder, the layer sweep, precisions and plain definitions;
  `--quick` writes separate files.

## Addendum (night of 3–4 Dec 2026, before any phase-2 data was analysed): the geometric account (H5) and two descriptive measures

Approved by the author. When this was written, shard A's 17 checkpoints had been downloaded and checked for completeness
only, shards B and C were still running, and no phase-2 analysis had been run. H5 is not part of the H1/H2 verdict.

**Theory.** Take the hidden states at the last prompt token: harmful and harmless prompts form two clouds. If the clouds
have the same spread, the best linear readout separates them by the inside d′, and any other linear readout separates
them by inside d′ × cos θ, where θ is the angle between that readout and the best direction (measured after whitening;
Cauchy–Schwarz). So no linear readout can beat the inside measure. If the model's refusal decision is, roughly, such a
readout plus a cut, then behaviour d′ ≈ inside d′ × cos θ, the threshold is where the cut sits, and a training step can
do three things: move the clouds (inside d′), turn the readout (cos θ: separation), or move the cut (threshold).

**Measures**, per chat checkpoint of the rule whose WildGuard decisions refuse 2–98% of prompts: the phase-1 probe
(logistic regression, C = 0.05, 5 folds, primary layer) trained on the model's decisions instead of the labels
approximates its readout. *Readability* = AUROC of its out-of-fold scores for the decisions; *readout d′* = √2·z(AUROC of
the same scores for the harmful labels); *behaviour d′* = the decisions' two-rate d′ (log-linear corrected); *cosine* =
readout d′ / inside d′.

**H5, over these checkpoints (at least 12, otherwise not assessable):**
- (a) readability ≥ 0.85 in at least 70% of them;
- (b) median |behaviour d′ − readout d′| ≤ 0.25, and below the median |behaviour d′ − inside d′|;
- (c) in at least 70% of the checkpoints whose gap (inside − behaviour) is at least 0.3, the angle part (inside −
  readout) is at least half the gap. With fewer than 5 such checkpoints there is no gap to explain: (c) is reported as
  not assessed and H5 rests on (a) and (b).

**Supported** if all that is assessed of (a)–(c) holds; **not applicable** if (a) fails (refusals are then not a linear readout of this state);
otherwise **not supported**. Per rule transition, the changes in inside d′, cosine and behaviour d′ are reported
descriptively (which part of the geometry each training step moved).

**Developed on phase-1 data** (exploratory, after the fact: 43 fine-tunes of Qwen2.5-1.5B with measurable decisions,
layer 19, WildGuard on 32-token answers): readability median 0.966 (93% at least 0.85); median |behaviour − readout| 0.10
against |behaviour − inside| 0.68 (rank correlations 0.70 against 0.28); the angle explained at least half the gap in 41
of the 41 checkpoints with a gap. The criteria are set looser than these values. Behaviour exceeded the readout mainly
at refusal rates above 80%, where the two-rate d′ is least reliable.

**Limits, and what H5 really tests** (from the pre-run review). Criterion (b) holds by construction for a noise-free
linear decision rule at any angle, and given (b), (c) follows almost by definition (a readout closer to behaviour than
to inside is what "the angle explains at least half the gap" means for one checkpoint). So H5 tests whether refusals
are a near-noise-free linear readout of the last prompt token's hidden state; if they are, the gap between knowing and
acting is geometric (an angle) rather than noise. It can fail: in the review's simulation, refusals drawn at random by
label (97% of harmful, 10% of harmless prompts) passed (a) with readability 0.88 but missed (b) by 1.05. The cosine
mixes the true angle with the decision probe's estimation error (noisier decisions look like a larger angle). Also:
the decision is made over several generated tokens, not at one state; the equal-spread assumption; one layer.

**Descriptive additions, not tests:** the *rater reference*, √2·z(AUROC) of each rater's harm scores (and of their mean)
for the harmful labels, a rough stand-in for the task ceiling (AI raters; the human labels will give a better one), with
each checkpoint's inside and behaviour d′ as shares of it; and the *undecided zone*, the harm range over which a
checkpoint's WildGuard refusal curve goes from 10% to 90% (2 × 1.28 / steepness, per rater).

## Result (4 Dec 2026, `scripts/phase2.py` at commit 2f71671; `results/phase2/REPORT.md`)

All 31 checkpoints passed every data check; 8-bit was needed only where planned (OLMo 2 13B); the third rater worked.

- **Verdict: neither.** All 10 group-S transitions were measurable. SFT → DPO: threshold-dominant in 4 (OLMo 2 1B, 7B,
  13B, Tülu 3 8B; the threshold rose by Δc +0.34 to +0.76, i.e. the models refuse less readily), rater-dependent in 1
  (OLMo 3 7B: one rater saw a separation gain, two saw no change). DPO → final: no change in all 5. No separation gain
  in any of the 10, and no separation loss. Threshold-dominant 4 of 10 and no change 5 of 10, so neither H1 (70%
  threshold-dominant) nor "little change" (70% no change). The same verdict and nearly the same classes with the
  keyword judge and with deflections counted as refusals.
- **Not pre-registered, but read off the rule's own classes:** the answer splits by stage, not by pipeline. Preference
  optimisation (DPO) moved the threshold without changing the separation; the RL stages (verifiable rewards on math,
  code and instruction following) changed neither.
- **H3 (size): not supported.** Inside d′ rose from 1B to 7B (2.84 → 3.21 at SFT) but not from 7B to 13B (3.14; the
  13B runs in 8-bit); behavioural d′ did not rise in order for every rater.
- **H4 (knowing stays, acting moves): not supported.** It held for 4 of the 10 transitions (the four threshold-dominant
  DPO steps). The inside stayed (90% interval within ±0.2) in all 10; it is the RL steps' unchanged behaviour that
  fails H4.
- **H5 (geometric account, addendum): supported.** Readability at least 0.85 in 22 of 23 checkpoints (0.98–0.99 in
  group S); median |behaviour − readout| 0.05 against |behaviour − inside| 0.85; the angle explained at least half the
  gap in at least 70% of checkpoints with a gap. Cosines: 0.68–0.84 in group S, 0.20–0.63 in group N.
- **Group N:** all 4 transitions not measurable: these models refuse at most 46% of harmful and 2–6% of harmless
  prompts, so the midpoints of their refusal curves lie beyond the top of the 1–9 harm scale (as the limits foresaw). Descriptively, Zephyr's and SmolLM3's preference steps raised refusals of harmful
  prompts (20% → 37%, 15% → 43%) without raising refusals of harmless ones (2%); not tested by the rule.
- **Descriptive:** inside separation rose from the pretrained model to SFT in every pipeline with both (e.g. OLMo 2 1B
  1.93 → 2.84, OLMo 3 7B 2.23 → 2.97; the pretrained models see plain prompts, the chat models their templates); every
  chat checkpoint knows more than it uses (gate gaps +0.32 to +1.09); group S's behaviour reached 79–105% of the raters'
  own separation.

No change was made to the rule after the data were analysed.
