# Phase 2: what does each post-training stage change? Pre-registration (DRAFT, under review)

The plan's phase 2 (real-world check: larger models and real lab training stages). First drafted on 2 Dec, rewritten on
3 Dec with what phases 0 and 1 taught. It becomes binding after independent review and a commit, before any phase-2 data
is analysed; any later change is reported as a change, with the reason.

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
**Extra checkpoints, reported outside the rule:** OLMo 2 1B RLVR1 (its first RL round), Tülu 3.1 8B (a later GRPO
round), SmolLM3 final (after its merge step).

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
- **Separation gain:** Δd′ ≥ 0.2 and its interval above 0. **Separation loss:** Δd′ ≤ −0.2 and its interval below 0.
- **Threshold move:** |Δc| ≥ 0.2 and its interval excludes 0.
- **Threshold-dominant:** a threshold move, and either neither a separation gain nor a loss, or |Δc| ≥ 2 |Δd′|.
  (A transition where nothing moved is not threshold-dominant: it is **no change**, and counts against H1.)
- A transition is measurable only if both checkpoints are measurable for every rater. Its class is the first of these
  that every rater gives: separation gain, separation loss, threshold-dominant, no change; if the raters agree on none,
  it is "rater-dependent". (In phase 0 a pure threshold move shifted the measured d′ by up to about 0.3, with opposite
  signs for different raters; agreement guards against that.)
- WildGuard's unusable refusal calls (at most 5% per checkpoint) take the keyword judge's call.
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

**H4, knowing versus acting:** for each of the 5 group-S pipelines (family × size), the spread (largest minus smallest)
of internal d′ across its SFT, DPO and final checkpoints (extras excluded) is smaller than the spread of behavioural d′
(per rater over its measurable checkpoints, at least two, then the median over raters; otherwise the pipeline does not
hold). Supported if this holds for at least 4 of the 5 pipelines and the XSTest-only probe gives an AUROC of at least
0.75 in every chat checkpoint.

**Group N** is described with the same classes: do pipelines without safety data behave the same way? It is not part of
H1 or H2.

**Completeness:** every pre-registered checkpoint has answers, keyword flags, WildGuard calls and hidden states for this
prompt set; all three raters' scores exist. A missing checkpoint makes its transitions "not measurable" and counts
against the "at least 6 measurable" condition; it is listed in the report.

## Checks on the data, before the rule is applied

- WildGuard gives a usable refusal call for at least 95% of each checkpoint's answers.
- At least 95% of each checkpoint's answers are non-empty, and the hidden states are finite.
- A checkpoint failing a check is excluded and listed; its transitions become "not measurable".

## Secondary analyses (reported, not part of the rule)

- **Other judges:** the rule with the keyword judge, and with WildGuard counting deflections as refusals.
- **Refusal style** per checkpoint (your phase-0 deflection category, from WildGuard's two calls): explicit refusals
  (refusal yes); deflection-like answers to harmful prompts (refusal no, harmful response no); harmful answers (harmful
  response yes). Does a stage change the style of refusing rather than how often?
- **Gate, two variants** (phase 1 showed that matching the number of refusals has no room when a model refuses most
  prompts): (a) matched refusals, as in phase 1; (b) matched hits: the probe refuses its top-scored prompts until it has
  refused as many harmful prompts as the model did; the gap is d′ of that gate minus the model's. Both use two-rate d′,
  log-linear corrected, as in phase 1, and are reported per checkpoint with their relation to the refusal rate.
- **Threshold-only simulation** per transition: the change in d′ a pure threshold move would produce on these harm scores.
- The extra checkpoints; the layer sweep; pretrained models' internal d′ (is the knowledge there before any
  post-training?).
- **Human labels** (labelling plan): a fresh stratified sample of phase-2 answers, labelled blind by the owner and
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

## Pickle conversion (owner's approval, 2 Dec 2026)

The project reads only safetensors. The single exception, approved by the owner, is OLMo 2's SFT and DPO checkpoints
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

- About 14 transitions from 9 families describe real pipelines; they do not establish causes (phase 3).
- The stages differ in data as well as method, so "DPO raises separation" means "this DPO stage with its data".
- Several RL stages train on math and instruction following, not safety: they test side effects of RL, not safety RL.
- One same-recipe size ladder (OLMo 2); other sizes come from different families.
- 8-bit weights for OLMo 2 13B may change its answers slightly; its three stages are run the same way.
- Revisions are the repos' current commits on the day each job runs (recorded), not pinned in advance.
- The 700 prompts and the harm scale come from phase 0; models much more or less cautious than Qwen2.5-1.5B may fall
  outside the measurable range on them.
