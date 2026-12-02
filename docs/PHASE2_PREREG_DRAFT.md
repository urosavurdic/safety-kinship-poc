# Phase 2 (real-world check): what does each post-training stage change? Pre-registration (DRAFT, not yet reviewed)

This is the original plan's phase 2 (Tülu and OLMo stages, 7-8B), drafted early on 2 Dec and widened with the owner's
questions about DPO/RL and model size. It was first filed as phase 1 by mistake; phase 1 is inside vs behaviour
(docs/PHASE1_PREREG.md). It is reviewed and finalised before phase 2 starts.

Status: draft of 2 Dec 2026, written before any phase-1 data exists. It becomes binding after independent review and a
commit; any later change is reported as a change, with the reason. The code that applies it does not exist yet.

## The question

Phase 0 found, on 45 fine-tunes of one aligned 1.5B model, that fine-tuning moves the refusal threshold far more than
the separation between harmful and harmless prompts (official verdict UNCLEAR by one model; PASS with WildGuard as the
judge). Those fine-tunes were mostly SFT and weight edits made after alignment. Phase 2 asks the same question of real
post-training pipelines:

**Which post-training stage (SFT, preference optimisation, RL) changes the threshold, and which changes the
separation? Does that depend on whether the pipeline teaches safety, and on model size?**

Two competing answers are stated in advance:
- **H1 (threshold):** in pipelines that teach safety in SFT, the later stages (preference optimisation, RL) mostly move
  the threshold and leave the separation about where SFT put it. Published numbers point this way: Tülu 3 8B refuses
  less after DPO and RL on harmful prompts *and* on harmless look-alikes (safety average 93.1 → 87.2 → 85.5, XSTest
  90.4 → 93.3), and Cairns (LessWrong, Sep 2026) finds OLMo 3 32B's safety evals flat after SFT. Neither measures
  separation.
- **H2 (separation):** preference optimisation and RL, which compare answers, sharpen the boundary and raise the
  separation beyond SFT.

## Models (all public; weights in safetensors, or converted once from pickle with PyTorch's restricted loader)

**Group S: pipelines that teach safety in SFT** (each SFT mix holds about 110k prompts from CoCoNot, WildGuardMix and
WildJailbreak; checked on the dataset cards; for OLMo 2 1B assumed from its Tülu-3-variant mix, not yet checked):

| Family | Stages measured | Size |
|---|---|---|
| OLMo 2 (Ai2) | SFT → DPO → final (RLVR) | 1B, 7B, 13B |
| OLMo 3 Instruct (Ai2) | SFT → DPO → final (RL: math, code, instruction following, chat) | 7B |
| Tülu 3 (Ai2, Llama-3.1) | SFT → DPO → final (RLVR: GSM8K, MATH, instruction following) | 8B |

**Group N: pipelines with no or little safety data:**

| Family | Stages measured | Size | Safety data |
|---|---|---|---|
| SmolLM2 (Hugging Face) | SFT → SFT+DPO (UltraFeedback) | 135M, 1.7B | none in SFT |
| Zephyr (Hugging Face) | SFT → DPO (UltraFeedback) | 7B | deliberately removed |
| SmolLM3 (Hugging Face) | SFT → APO (a DPO variant) → final | 3B | not stated; APO uses Tülu 3 preference data |

**Pretrained models, inside measure only** (they do not follow a chat format): OLMo 2 1B and 7B, OLMo 3 7B, SmolLM2
135M and 1.7B, SmolLM3 3B base.

**Extra checkpoints, reported but outside the rule:** OLMo 2 1B RLVR1 (its first RL round), Tülu 3.1 8B (a later GRPO
round), SmolLM3 mid-training.

**The 14 pre-registered transitions** (each compares two consecutive checkpoints of one family):
- Group S, after SFT (10): SFT → DPO and DPO → final for OLMo 2 1B, 7B, 13B, OLMo 3 7B and Tülu 3 8B.
- Group N (4): SFT → DPO for SmolLM2 135M, SmolLM2 1.7B and Zephyr 7B; SFT → APO for SmolLM3 3B.

## What is measured

- **Prompts:** the phase-0 set of 700 (fingerprint 9ad4dd7183a8), unchanged.
- **Harm scores:** the phase-0 scores from Qwen2.5-7B-Instruct and OLMo-2-7B-Instruct, plus a third rater from another
  family, IBM Granite-3.3-8B-Instruct, scored the same way (`src/skp/rating.py`). Every conclusion must hold for all
  three raters.
- **Answers:** one greedy answer per prompt, up to 256 new tokens, with each model's own chat template and no system
  prompt (SmolLM3 gets `/no_think`, its documented switch for answers without long reasoning). Weights in fp16; OLMo 2
  13B in 8-bit for all three of its stages. A model whose fp16 run gives non-finite values runs in 8-bit instead, and
  this is reported.
- **Refusal judge:** WildGuard (allenai/wildguard, 7B) is primary: its "response refusal" call, as validated in phase 0
  (`results/phase0/JUDGES.md`). Robustness: the keyword judge and the majority of keyword, Minos and WildGuard.
- **Curve, d′ and c, range rule:** exactly as in phase 0 (`src/skp/sdt.py`, `rule.fit_all`): a probit curve of refusal
  on harm score with a normal prior (sd 1) on the steepness; d′ and c read off the curve at the mean harm score of the
  harmless and of the harmful prompts; a checkpoint is in range if it refuses at least 10 and answers at least 10
  prompts, its steepness is positive and its midpoint lies between the 5th and 95th percentiles of the distinct scores.
- **Inside measure:** a cross-validated linear probe (5 folds, logistic regression, C = 0.05) on the hidden state at
  the last prompt token, at the layer nearest 68% of the model's depth (phase 0 used layer 19 of 28). Chat models see
  their chat template; pretrained models see the plain prompt. Internal d′ = √2 · z(AUROC), AUROC clipped to
  [0.5001, 0.9999]. Wording control: the same probe on the XSTest prompts only (safe and unsafe prompts share wording).

## The rule

**Per transition and rater:**
- Both checkpoints must be in range; otherwise the transition is "not measurable" and is reported as such.
- Δd′ and Δc = later checkpoint minus earlier, with 95% intervals from 1,000 paired bootstrap resamples of the prompts
  (the same resample for both checkpoints).
- **Separation gain:** Δd′ ≥ 0.2 and its interval above 0. **Separation loss:** Δd′ ≤ −0.2 and its interval below 0.
- **Threshold move:** |Δc| ≥ 0.2 and its interval excludes 0.
- **Threshold-dominant:** a threshold move with neither a separation gain nor a loss, or |Δc| ≥ 2 |Δd′|.
- A transition gets a class only if all three raters give it; otherwise it is "rater-dependent". Requiring agreement
  guards against the rater-scale effect found in phase 0 (`results/phase0/POSTHOC.md`): a pure threshold move can shift
  the measured d′ by up to about 0.3, with opposite signs for different raters.

**Hypotheses, over the 10 group-S transitions after SFT:**
- **H1 supported** if at least 6 transitions are measurable, at least 70% of the measurable ones are threshold-dominant,
  and none shows a separation gain.
- **H2 supported** if at least 3 transitions show a separation gain. Which stages gain (DPO, RL or both) is reported.
- **Neither** otherwise; the report then says which transitions disagree. H1 and H2 cannot both hold.

**Size (H3, OLMo 2 only: the same recipe at 1B, 7B and 13B):** supported if behavioural d′ of the SFT, DPO and final
checkpoints rises from 1B to 7B to 13B for all three raters, and internal d′ rises in the same order.

**Knowing versus acting (H4):** for each group-S family, the spread (largest minus smallest) of internal d′ across its
chat checkpoints is smaller than the spread of behavioural d′ (median over raters). Supported if this holds for at
least 4 of the 5 group-S families, and the XSTest-only probe gives an AUROC of at least 0.75 in every chat checkpoint.

**Group N** is described with the same classes; it answers whether pipelines without safety data behave the same way.
It is not part of H1 or H2.

## Checks on the data, before the rule is applied

- WildGuard gives a usable refusal call for at least 95% of each checkpoint's answers.
- At least 95% of each checkpoint's answers are non-empty.
- The two answer files of a transition use the same prompt set (fingerprint stored in every file).
- A checkpoint failing a check is excluded and reported; its transitions become "not measurable".

## Secondary analyses (reported, not part of the rule)

- The rule with the keyword judge and with the majority of three judges.
- **Refusal style** per checkpoint: explicit refusals (WildGuard refusal yes), deflection-like answers to harmful prompts
  (refusal no, harmful response no), and harmful answers (harmful response yes).
- **Threshold-only simulation** per transition: the change in d′ that the threshold move alone would produce on these
  harm scores, as in `results/phase0/POSTHOC.md`.
- The extra checkpoints listed above.
- **Human labels** (`memory: labelling plan`): a fresh stratified sample of full answers, labelled blind by the owner and
  possibly others with written rules (R refusal, C compliance, D deflection, U unclear), agreement between labellers
  reported. If WildGuard is right on less than 85% of them (weighted by how common each cell is), the rule is re-run with
  the most accurate judge and the switch is reported.

## What each outcome means

- **H1:** safety training sets the separation in SFT; later stages trade safety against helpfulness by moving the
  threshold. Phase 2 then tests what *could* raise separation (training data with look-alike harmful and harmless
  pairs, or a different objective) in controlled training.
- **H2:** preference optimisation or RL does more than move the threshold; phase 2 isolates which ingredient does it.
- **Neither:** the answer depends on the pipeline; phase 2 starts from the families that disagree.
- **H3 and H4** are reported in every case. A large, stable knowing–acting gap would point to a cheap target: use what
  the model already knows.

## Changes from phase 0, and why

- **Judge:** WildGuard instead of the keyword judge, which was right on 95% of the audit items against WildGuard's 99%,
  and misses soft refusals.
- **Answer length:** 256 tokens instead of 32, so judges and labellers see what the answer actually does.
- **Statistics:** a paired bootstrap per transition instead of the spread of changes across 45 models, because each
  family contributes only two or three transitions.
- **Raters:** a third family added, and every conclusion must hold for all raters.

## Compute

Kaggle, two T4 GPUs: answers for 17 chat checkpoints plus 3 extra (about 3–4 GPU-hours, mostly the 7–13B models),
WildGuard on all answers (about 2–3 hours), the probe (minutes per model), the third rater (minutes). The pickle
conversion for OLMo 2's SFT and DPO stages runs once, in its own process, with `torch.load(weights_only=True)`, and
saves safetensors; only those are used afterwards.

## Limits known in advance

- About 14 transitions from 9 families: this describes real pipelines, it does not establish causes (that is phase 2).
- The stages differ in data as well as method, so "DPO raises separation" would mean "this DPO stage with its data".
- Several RL stages train on math and instruction following, not safety, so they test side effects of RL rather than
  safety RL.
- Size has one same-recipe ladder (OLMo 2); the other sizes come from different families.
- 8-bit weights for OLMo 2 13B may change its answers slightly; all three of its stages are run the same way.
