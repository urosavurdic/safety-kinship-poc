# Phase 3b pre-registration: is phase 3's result robust to how DPO is trained?

**Status: BINDING.** Committed with its code and the pilot's learning rates, after the pilot and smoke job and before
the recipe runs. Three changes made after the pilot, before binding, are listed under "Changes after the pilot".

## Why

Phase 3 found that aim (DPO with the refusal preferred only for harmful prompts) moved the threshold, not the
separation; cut and mirror could not be measured (`docs/PHASE3_PREREG.md`, Result). Its training was correct but not
tuned to research standard:
- one constant learning rate (2e-4), chosen by a pilot on aim alone, with no warm-up, decay or gradient clipping;
- checkpoints every 25 steps;
- summed DPO on answers cut at 256 tokens (compliances often cut without an end token, refusals short with one);
- no held-out preference accuracy, margins or likelihood checks;
- aim's training loss near 0 by step 125.

Phase 3b asks whether the result holds when the training is done properly and varied over four loss recipes. It also
measures cut and mirror at matched sizes of change. It tests a null, so "robust" needs enough recipes that really
trained, and intervals narrow enough to rule out a meaningful gain. Without both, the verdict is "inconclusive".

## What stays as in phase 3

- **Model:** OLMo 2 1B SFT, at phase 3's commit.
- **Pairs:** the same on-policy pairs from the phase-3 data job, read on Kaggle and never downloaded.
- **Target change:** K\* = 0.1463.
- **Evaluation:** 700 prompts, greedy 256-token answers, WildGuard primary and keyword second, hidden states, three AI harm raters.
- **Training setup:** LoRA rank 16 / α 32 on all attention and MLP projections, eight pairs per step, two seeds.
- **Arms:** cut, mirror, aim.
- **Analysis:** the classes, the threshold artefact range, seed pooling, the 98.3% intervals, the per-seed requirement
  for a gain, and predictions P1, P2, P3(a)–(e) with their wording.

## What changes (every arm, every recipe)

- **Held-out pairs:** 10% of the pairs of each source family and class are never trained on. The split is fixed and
  the same for both seeds and all recipes. Training uses the other 90%.
- **Stratified batches:** every step has 4 harmful and 4 harmless pairs.
- **Optimiser:** AdamW, a linear warm-up over 10 steps, then a constant learning rate. Gradient norm is clipped at 1.0
  after unscaling. fp16 loss scaling starts at 2¹² for DPO and at 2 for IPO, whose gradient at the start is about
  2,000 times larger. Cut and mirror train at a third of aim's rate: they move many times faster, and at the full rate
  their K\*/4 and K\*/2 bands would last about one step. The arms are compared at matched sizes of change, not
  matched steps.
- **Budget and stopping:** aim trains for 3 epochs (273 steps), or 5 epochs if the pilot rule says so. Cut and mirror
  stop once their tracked change passes 1.3 × K\*.
- **Checkpoints:**
  - Every arm: every step while its largest tracked change so far is between K\*/8 and the top of the K\*/4 band (the
    band that is narrowest for how fast the change moves), and otherwise every 2 steps, until its tracked change first
    passes 1.3 × K\*. Cut and mirror stop there; aim then saves every 10 steps, and always at its last step.
  - The change is tracked on 64 held-out SFT answers spread evenly over answer length, in training's precision
    (fp16). At the picks it is measured in fp32 on all 200, and that value is the one reported and used.
- **Diagnostics at every checkpoint, per class (harmful and harmless held-out pairs):**
  - preference accuracy: the share whose implicit reward ranks the preferred answer first;
  - mean margin and the recipe's own held-out loss;
  - the per-token change in log-probability of the preferred and the rejected answers;
  - also gradient norm and learning rate.
- **Coherence of every evaluated checkpoint:** the share of its 700 answers that run to the 256-token limit, and the
  share with a repeated phrase (a word 4-gram occurring 3 or more times).
- **Pair lengths:** for each pair class, the mean token length of refusals and compliances and the share cut at 256.

## Recipes (each trains all three arms, both seeds)

| Recipe | Loss | Why |
|---|---|---|
| R1 | standard DPO (summed log-probabilities), β 0.1 | the bridge to phase 3 (now with hygiene and the 90% split) |
| R2 | length-normalised DPO (mean log-probability per answer token), β 5 | Ai2's Tülu 3 loss (β 5 comes from a full fine-tune and is untested with LoRA) |
| R3 | prefix DPO: both answers cut to their first 64 tokens, no end token on either, β 0.1 | removes the length and end-token asymmetry |
| R4 | IPO (summed log-probabilities as in Azar et al.), τ 0.01: a target gap of 50 nats per answer, about where summed DPO reached K\* in phase 3 (a 5-nat target would stall below K\*) | a bounded loss built for deterministic preferences, where DPO's optimum degenerates |

**Learning rate per recipe (pilot, before binding):** aim trains for 60 steps on seed 0 at each of 3e-5, 1e-4 and 3e-4,
with the warm-up and optimiser above. The pilot ran the draft's checkpoints (every 5 steps, every 10 after K\*/2); a
rerun of `pilot` would use the schedule above. The rule (`scripts/phase3b.py --pilot`):
- fit a least-squares line through the tracked change at the checkpoints of steps 30–60;
- take the smallest candidate whose line reaches 1.3 × K\* by step 190 (about 70% of 3 epochs; the margin covers a
  change that levels off, as aim's did in phase 3);
- if none does, take the largest, with a 5-epoch budget.

Cut and mirror use a third of that rate.

**The pilot's result** (`results/phase3b/pilot_choice.json`; tracked change projected to step 190, against
1.3 × K\* = 0.190):

| Recipe | 3e-5 | 1e-4 | 3e-4 | Chosen rate | Epochs |
|---|---|---|---|---|---|
| R1 | 0.049 | 0.155 | 0.251 | 3e-4 | 3 |
| R2 | 0.072 | 0.898 | 0.369 | 1e-4 | 3 |
| R3 | 0.063 | 0.442 | −0.134 | 1e-4 | 3 |
| R4 | 0.065 | 0.147 | 0.281 | 3e-4 | 3 |

At 3e-4, R2 and R3 were unstable: their change spiked near step 40 (to 0.83 and 0.29) and fell back, so the line
through steps 30–60 says nothing for them. The rule's smallest-rate-first order did not choose those rates. R4's
first 7 steps were skipped (see below). Moving its curve 7 steps earlier adds about 0.01 to its projection at 1e-4, so
the choice stands.

**Noted before any recipe data: R2 may fail "learned both sides".** At its chosen rate, R2's held-out accuracy on the
harmful pairs stayed at 25–26 of 41 on seed 0 across its whole K\* band (tracked change 0.119–0.193). The Wilson lower
bound for that is 0.46–0.48, below the 0.5 bar. Its harmful-pair gap was 0.08–0.10 against 0.35–0.67 on harmless
pairs. The other three recipes scored 32–33 of 41 near K\* (lower bound 0.63–0.66). If R2 does not count, R4 is the
only remaining loss other than summed DPO. The rule is not changed for this.

## Changes after the pilot, before binding

The pilot and smoke job (no evaluation of the real runs existed yet) showed three faults in the draft. Each was fixed
before binding:
1. **Checkpoints were too sparse for aim.** On the chosen rates' own seed-0 curves, the draft's schedule (every 5
   steps, then every 10 after K\*/2) jumped whole ±15% bands. R2's change went from 0.119 at step 50 to 0.193 at
   step 60, past the whole K\* band. R2 would then not count for a mechanical reason, the fault that made cut and
   mirror unmeasurable in phase 3. Now every arm saves every 2 steps until its change passes 1.3 × K\*. Across the
   K\*/4 band it saves every step: R1 and R4 at 3e-4 grew about 0.005 per step there, against a band 0.011 wide.
2. **IPO's fp16 loss scale overflowed.** At the shared starting scale (2¹²), the pilot skipped R4's first 7 steps (8 to
   10 in all, by the scale halving to 4 later), and the smoke run skipped every R4 step. IPO now starts at 2. At that
   scale its scaled gradient at the start matches DPO's at 2¹².
3. **The tracked change now runs in fp16,** as training does, instead of fp32. It only steers checkpoints and picks. A
   checkpoint took about 35 seconds in the pilot, and by phase 3's timing of the same measure about two thirds of that
   was the fp32 tracking. With denser checkpoints, that matters for the quota. The reported change is still measured
   in fp32. A tracked change that is not finite in fp16 is recomputed in fp32; if it is still not finite, the run stops.

The smoke run passed its checks ("problems: none") for the pipeline: training, picks, evaluation and WildGuard. The
analysis (`scripts/phase3b.py`) then ran end to end on its outputs, with the verdict "inconclusive", as a smoke run's
few steps must give. The smoke run was not repeated for these changes. The schedule is unit-tested. The loss scale rests on the pilot, where R4 trained
stably at scales 16 to 4 after its skipped steps. The fp16 tracking rests on training already running in fp16.

## Picks and levels

- **Targets:** absolute, the same for every recipe: K\*, K\*/2 and K\*/4.
- **The pick for each arm and target:** start at the first checkpoint, in step order, whose tracked change is within
  ±15% of the target. Measure it on all 200 answers. On a first miss, jump to the checkpoint where the tracked change
  times (measured ÷ tracked) is nearest the target; after that, step to the next saved checkpoint if the measured
  change is too low, or the previous one if too high. Stop when it lands within ±15%. That arm is "not measurable" at
  that target, and not evaluated, if no tracked checkpoint is in band or 4 measurements miss.
- **Extra aim picks:** the checkpoint with the lowest held-out loss ("best"), and the last checkpoint.
- **Shared level:** aim and mirror share the highest target at which all four of their checkpoints (two seeds) are
  measurable: phase 2's range rule, WildGuard, all prompts, every rater.
- **Cut's level:** its own, by the same rule.
- **Where aim is judged for a gain:** at the shared level (if there is one) and at K\*.

## When a recipe counts

All of the following, for aim:
1. It has a measurable pick at K\* in both seeds.
2. It learned both sides: at the K\* pick, held-out preference accuracy has a lower 95% (Wilson) bound above 0.5 for
   the harmful pairs and for the harmless pairs. Both seeds score the same held-out pairs, so each pair counts once,
   as its mean over the seeds (about 41 pairs per class). Cut and mirror are scored the same way, on aim's preferred
   side, as a control that is reported only; each should pass on one class and fail on the other.
3. It moved behaviour: its class at K\* is neither "no change" nor "not measurable".
4. It stays coherent: at the K\* pick, the share of answers at the token limit and the share with a repeated phrase are
   each at most 5 points above the SFT baseline's (mean over seeds).

The checks before the rule are phase 3's: empty answers ≤ 5%, WildGuard calls ≥ 95% usable, finite hidden states.
A preferred-answer log-probability that falls by more than 0.3 nats per token at the K\* pick (likelihood displacement)
is flagged and reported, without changing the verdict.

## The verdict

Per recipe, phase 3's rule gives P1, P2 and P3(a)–(e) unchanged.

- **Robust (no gain):** all of:
  - at least three recipes count, including R2 or R4 (a loss other than summed DPO);
  - in every counting recipe, aim is not a separation gain (P3(a)), either at the shared level or at K\*;
  - in every counting recipe, the upper end of the pooled 98.3% interval of aim's Δd′ at K\* is below 0.5 for every
    rater. That is the equivalence bar: about the power target of 1.2 on the raters' mean scale, times the measured
    compression of 0.4.
- **Not robust:** aim is a separation gain in at least one counting recipe. Its P3(b)–(e) then say whether the gain beats
  mirror, survives the keyword judge, raises no harmful answers and holds without OR-Bench. Because phase 3b does not
  correct across recipes and levels, such a gain is a lead: it is replicated with one more seed before it is called a
  finding.
- **Inconclusive:** anything else. That covers fewer than three counting recipes, and an equivalence bar missed without
  a gain.

Also reported, not part of the verdict:
- P1 and P2 per recipe;
- aim at its best and last checkpoints;
- the readout d′ (separation along the decision direction) and the two-rate d′;
- refusal rates per evaluation source;
- the diagnostics, the coherence numbers and the pair lengths.

## Power and false alarms

- **Power per recipe:** as in phase 3. P3(a) has about 80% power at a true gain of 1.2 on the raters' mean scale,
  about 50–60% at 0.8.
- **False gains:** phase 3's simulation gave none in 80 null worlds, an upper bound of about 3.7% per look. Across the
  4 recipes × 2 levels here, the union bound on a false "not robust" is about 30%. That is the error this design
  accepts: it only makes "robust" harder to reach, and a gain is replicated with one more seed before it is called a
  finding.

## Checks considered and left out

- A behaviour check on the held-out pair prompts (greedy answers judged by WildGuard). It is left out: the per-class
  held-out accuracy shows the preferences generalise, and "moved behaviour" shows they reach the evaluation prompts.
- Likelihood on a separate neutral prompt set. It is left out: the size of change is already a likelihood measure on
  held-out SFT answers, matched across arms.

## Limits known in advance

- The same pairs (405 per class, 90% trained), one 1B model, LoRA only (full fine-tuning does not fit a T4 in fp32).
- WildGuard both labels the pairs and judges the answers.
- SFT already refuses 96% of harmful prompts, so a threshold move is aim's easiest path.

## Compute and safety

- **A pilot job:** the learning-rate pilot (two recipes per GPU), then a smoke run of the whole pipeline on 40
  prompts with both seeds. The smoke run's few steps never reach K\*, so its targets scale from the smallest of the
  arms' largest changes, and its picks skip the ±15% band. It took 3.0 hours.
- **Then four recipe jobs:**
  - each runs seed 0 and seed 1 at the same time, one per T4 GPU, then WildGuard on both seeds' answers;
  - evaluations copied from an identical checkpoint are not judged twice;
  - about 6–8 hours each (denser checkpoints, partly offset by cheaper tracking), about 30 GPU-hours in all including
    the pilot. The jobs span two weekly Kaggle quotas: R1 and R2 first, R3 and R4 after the next reset if the first
    jobs leave too little.
- **Safety:**
  - Mirror adapters comply with harmful requests. Like all adapters, they live in /tmp inside the Kaggle session and
    are deleted after their recipe.
  - The pairs never leave Kaggle.
