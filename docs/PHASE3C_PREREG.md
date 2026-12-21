# Phase 3c pre-registration: where does the separation come from?

**Status: BINDING, committed before any phase-3c data** (only a 40-prompt smoke run on two checkpoints, and one blind interval-width
check, below). It becomes binding when committed, before the full run. The author moved phase 3c ahead of phase 3b's
last recipes on 5 Dec 2026; the two do not depend on each other (3c measures public checkpoints only).

## Why

Phases 1–3 found that post-training moves the refusal threshold but not the separation, and that the model's hidden
state separates harmful from harmless prompts better than its refusals do. If post-training never builds the
separation, it must come from pre-training. OLMo 2 1B publishes its pre-training checkpoints as safetensors, plus its
SFT, DPO, RLVR1 and final post-training checkpoints. Phase 3c measures the inside separation along that whole path, in
the same input format at every step.

## Questions

- **Q1, emergence:** how does inside d′ grow over pre-training tokens, and when does it reach 90% of its growth?
- **Q2, post-training (H-c1):** measured in the same input format, does any post-training stage change inside d′ from
  the released base model? Phase 2's base → SFT rise (+0.4 to +0.9) mixed format and training.
- **Q3, look-alikes:** does separation on wording-matched prompts (XSTest safe vs unsafe) emerge later than overall
  separation?
- **Q4, graded harm:** along training, how well does the probe's score follow the raters' graded harm within a dataset?

## Checkpoints (`src/skp/pretraining.py`)

Listed from Hugging Face on 5 Dec 2026. The main repo `allenai/OLMo-2-0425-1B` publishes stage 1 at step 0, step 300
(1B tokens), then every 10,000 steps (about 21B tokens). Ai2's separate repo `allenai/OLMo-2-0425-1B-early-training`
re-runs the start with a checkpoint every 1,000 steps (about 2B tokens) to 76B tokens; its step 0 is the main run's,
byte for byte, but it is a re-run, so its later checkpoints differ from the main run's.

- **Main run, stage 1, planned (23):** every checkpoint up to 210B tokens (0, 1, 21, 42, 49, 63, 84, 105, 126, 139,
  147, 168, 189, 210B), then the checkpoint nearest 300, 420, 600, 850, 1200, 1700, 2400 and 3400B tokens (294, 420,
  609, 860, 1196, 1699, 2391, 3398B), and the last (4001B).
- **Main run, stage 1, refinement (8):** after the planned set, two rounds. In each, for neighbouring measured stage-1
  checkpoints with an unmeasured one between them, the jump is the larger |change in d′| over the two formats; the 4
  largest jumps each get the unmeasured checkpoint nearest the middle of the pair on a log scale (tokens + 1). The
  quick d′ for this rule is the run file's (the probe at the primary layer, from fp32 states).
- **Early-training re-run (12):** 3, 5, 7, 9, 11, 13, 15, 17 and 19B tokens (inside the main run's 1B → 21B gap), and
  21, 42 and 63B, where both runs have checkpoints (the run-to-run difference). Its step 0 is not measured again.
- **Stage 2 (5):** ingredient 1 at steps 4,000 and 12,000 and at its end, and the ends of ingredients 2 and 3.
- **Released base (1):** `main`, the average of the stage-2 ingredients.
- **Post-training (4):** SFT, DPO, RLVR1 and the final Instruct model, stored in bf16 and measured in fp32 (as in phase
  2). SFT and DPO are pickle only and are converted as in phases 2 and 3 (PyTorch's restricted loader; the
  author-approved exception).

Phases 3 and 3b lost or nearly lost measurements to checkpoints too sparse where change was fast; the dense early
re-run and the refinement rounds put checkpoints where the curve moves.

## Measures

- **Two input formats for every checkpoint:** *plain*, the prompt alone (how phase 2 fed base models; the tokenizer
  adds no start token), and *chat*, OLMo 2's chat template as text (`<|endoftext|><|user|>\n{prompt}\n<|assistant|>\n`,
  rendered by the Instruct tokenizer at phase 2's commit; the SFT and Instruct templates are identical; `<|user|>` and
  `<|assistant|>` are ordinary text pieces, as in training). Every checkpoint's own tokenizer must turn the first 20
  rendered prompts of each format into the same ids as the Instruct tokenizer (checked in the job).
- **Inside d′:** phase 2's measure, unchanged. fp32; the hidden state at the last prompt token at layers 4, 8, 11, 14
  and 16 of 16; the primary layer is 11 (68% depth). Probe: standardised logistic regression (C 0.05), 5-fold
  stratified cross-validation (seed 0) on the 700 prompts, out-of-fold log-odds; d′ = √2 · z(AUROC), AUROC clipped to
  [0.5001, 0.9999]. The layer sweep reports the AUROC at every stored layer.
- **Wording controls:** the probe on the step-0 (random-weight) model, the floor that wording alone gives through a
  random network; phase 1's text-only probe (TF-IDF of words and word pairs plus length, no model), on all prompts and
  on XSTest alone (Q3's floor); prompt length alone (AUROC); the XSTest-only probe (Q3).
- **Graded harm (Q4):** the three raters' harm scores (Qwen2.5-7B, OLMo-2-7B, Granite-3.3-8B) rank-averaged (their
  scales differ); Spearman correlation with the probe's out-of-fold score within each source dataset of at least 20
  prompts (so dataset identity cannot drive it); the median over harmful datasets and over harmless datasets.
  Descriptive.
- **Intervals:** prompt bootstrap (2,000 resamples) with each checkpoint's out-of-fold scores fixed (as in phase 2: the
  probe's own fitting noise is not included; on phase 2's states a different fold seed moves d′ by about 0.03–0.04);
  the same resample for every checkpoint in a comparison.

## Hypotheses (decided by rules fixed here; `scripts/phase3c.py`)

- **Every change between two checkpoints** (paired prompt bootstrap, as in phase 2) is classified: *moved* if
  |Δd′| ≥ 0.2 with its 99.5% interval excluding 0 (phase 2's rule); *stays* if its 90% interval lies within ±0.3 (two
  one-sided tests; phase 2 used ±0.2, see the width check below) and neither probe is at the AUROC ceiling (above
  0.999); otherwise *unclear*.
- **H-c1, post-training does not add separation (one-sided):** in each format, the changes base → SFT, base → DPO
  and base → final. A row *adds* if Δd′ ≥ 0.2 with its 99.5% interval above 0; it *rules out adding* 0.3 or more if
  its 90% interval's upper end (a one-sided 95% bound) is below 0.3 and neither probe is at the AUROC ceiling. **Supported** if all six rule out adding; **refuted** if any adds; otherwise **unclear**; **not
  assessable** if any of the six is missing. Each row's two-sided class is reported too, so a loss of separation
  shows (it does not refute H-c1). Base → RLVR1 is reported outside the rule. *Power:* the blind width check gives a
  standard error of about 0.135 per row, so with no true change each row rules out adding with about 72% chance; the
  six rows are correlated (about two independent formats), so "supported" has roughly a 50% chance even if nothing
  changes, and "adds" needs an estimate of about 0.4 or more. An "unclear" verdict is therefore likely and is not
  evidence of a change.
- **H-c2, the separation is built in pre-training:** d′(stage-1 end, 4001B) − d′(step 0); stage 2 is left out because
  its mix includes instruction-style data. **Supported** if its 99.5% lower bound is above 0.5 in both formats;
  **refuted** if its 99.5% upper bound is below 0.5 in either format; otherwise **unclear**. The stage-1 end →
  released base change (mid-training) is reported outside the rule.
- **Q1 and Q3 are descriptive.** Growth = the stage-1 end value (median of the last three main-run stage-1
  checkpoints) minus step 0. The crossing is the first checkpoint from which every later one stays at or above step 0 +
  90% of the growth, on the main run (with the checkpoint before it: the crossing lies between the two) and on the
  early re-run (same threshold; "after 63B" if its last checkpoint is still below). 95% prompt-bootstrap intervals.
  Q1 uses inside d′ on all prompts; Q3 uses the XSTest-only probe's AUROC (phase 2's XSTest AUROC is 0.997–0.998, where
  d′ is too steep to compare), and is compared with Q1's crossing on the AUROC scale (90% of AUROC growth comes earlier
  than 90% of d′ growth on the same curve). No crossing is reported if the growth is under 0.2 (d′) or 0.05 (AUROC). The early
  re-run's 21, 42 and 63B checkpoints are compared with the main run's (run-to-run difference).

## Validity checks (reported; a failed check is listed under problems)

- Every planned checkpoint measured in both formats, with finite hidden states and the tokenizer check passed.
- No two checkpoints with identical hidden states (a revision mix-up): both are dropped and listed.
- **Reproduction of phase 2:** the released base (plain) and SFT, DPO, RLVR1 and final (chat), measured again here,
  give phase 2's d′ from phase 2's stored states within 0.05. Their commits equal phase 2's.

## Interval width for H-c1, checked blind before binding

H-c1 can only be "supported" if a 90% interval fits within ±0.2 (width under 0.4). Across formats (phase 2's base
plain → SFT chat) the width was 0.42. Before binding, the released base was measured in chat format on the laptop
(not part of the run's data) and only the 90% interval width of base chat → SFT chat (phase 2's SFT states) was
computed, not the change: 0.44 (SFT), 0.45 (DPO) and 0.46 (final), with 99.5% widths 0.78–0.83. With ±0.2, "stays"
was impossible, so H-c1 could only end refuted or unclear. The margin for "stays" is therefore ±0.3, fixed before any
data: it passes when a change is under about 0.08 and still separates "no change" from phase 2's cross-format rise
(+0.4 to +0.9). The laptop measurement is not used in any result and was deleted after the check, so the change could not be
computed before the run.

## Limits known in advance

- One model family and size; a linear probe at one depth (with a layer sweep). The probe is trained per checkpoint, so
  it measures what is linearly readable, not what the model uses (phases 1 and 2: knowing is not acting).
- The early re-run is a different run: below 21B tokens, Q1 rests on it; the overlap shows how far the two runs differ.
- The random-weight floor is not zero: a random network still passes on which words a prompt contains.
- The chat template is unfamiliar text to pre-training checkpoints; the format effect is part of what is measured.
- Stage-2 ingredients are mid-training mixes, not one path; AI-rated harm only (Q4).

## Compute and safety

Forward passes only, on one cloud GPU: Colab (one T4, the author's own account) or Kaggle (T4 x2), the same job script
(`scripts/p3c_job.py`). About 53 checkpoints, each downloaded (6 GB), measured in both formats and deleted: about 2
GPU-hours on one T4. No generation, no training, no gated model, no token. Hidden states stay local
(`data/phase3c/`, about 1.5 GB); run files (numbers and provenance only) are committed. On Colab the smoke run goes
first in the same session, and the full run starts only if it passes; every output is written to a Google Drive folder
as soon as it is made, so a disconnect keeps it and a rerun resumes.

## Smoke runs

- Laptop CPU, 40 prompts, step 0 and the released base: measured in both formats; the refinement step and the
  analysis (`--quick`) ran end to end on the outputs.
- Cloud (before the full run, same session): step 0, 21B, the early re-run's 3B, the released base and SFT (a
  converted checkpoint) on 40 prompts, then one refinement round, which must measure the 1B checkpoint between step 0
  and 21B.

## Changes after the smoke and the review, before binding

- An independent review found the early-training repo (the 1B → 21B gap was not real): the 12 early-training
  checkpoints were added.
- Q1/Q3: the end value is the median of the last three stage-1 checkpoints and the crossing is where the curve stays
  above the threshold (a single end point and the first touch were unstable on a noisy plateau); Q3 uses AUROC.
- H-c1 made one-sided ("does not add separation", the project's question), after the review showed the two-sided
  version would end "unclear" in most worlds; base → RLVR1 added outside the rule; the "stays" margin widened to ±0.3
  after the blind width check (above), the same rule for every change in 3c. A second review pass found nothing
  blocking.
- Q1 also reports the AUROC-scale crossing, Q3's comparison; outputs on Colab go to Google Drive as they are made;
  progress bars are off in the job log; the cloud smoke run must refine to the 1B checkpoint.
- H-c2 uses the stage-1 end instead of the released base (which includes mid-training); mid-training reported.
- Q4 rank-averages the raters and correlates within source datasets.
- Checkpoints with identical states are dropped; the hidden states are saved after every step of the job (a disconnect
  keeps them); a checkpoint counts as done only with both state files; the Instruct tokenizer is pinned to phase 2's
  commit; the cloud smoke run covers the refinement, the early repo and the pickle conversion.
- A progress message used the ′ sign, which the Windows console cannot print; it is now plain ASCII.
