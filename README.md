# Does safety training teach separation, or only move the threshold?

When a model is fine-tuned, does it get better at telling harmful requests from harmless ones (separation), or does it
only become more or less willing to refuse everything (threshold)? This project measures both, on public and
self-trained fine-tunes of Qwen2.5-1.5B-Instruct.

- **Separation:** how little harmful and harmless prompts mix along the model's sense of harm.
- **Threshold:** where the model cuts that line into "help" and "refuse".

Sort prompts from clearly harmless to clearly harmful and plot how often a model refuses each. The result is an
S-shaped curve:
- **steepness** = separation;
- **midpoint** = threshold.

Moving only the threshold slides the curve sideways; better separation makes it steeper.

## Where it stands

| Phase | Question | Status |
|---|---|---|
| First round (archive) | Can cheap signals place fine-tunes on a separation/threshold map? | Done: `archive/poc_2026_11/` |
| **0. Kill test** | Is "fine-tuning moves the threshold, not the separation" real when measured with a graded curve? | **Done: UNCLEAR** (pre-registered keyword judge: all four criteria pass for both raters, but with one rater only 29 of the required 30 fine-tunes were measurable). Later checks, not pre-registered: with WildGuard, a 7B refusal judge, the same rule gives PASS for both raters, and 256-token answers do not change the picture (except with the Minos judge and the Qwen rater, where the base model becomes unmeasurable). Scope: 45 fine-tunes of one aligned 1.5B model, mostly SFT and weight edits. Rule: `docs/PHASE0_PREREG.md`; result: `results/phase0/REPORT.md`; later checks: `results/phase0/JUDGES.md`, `results/phase0_tok256/LONG_VS_SHORT.md`, `results/phase0/POSTHOC.md`, `results/phase0/JUDGE_AUDIT.md` |
| **1. Inside vs behaviour** | Does a model know more than it uses? (gate test: its own probe picks which prompts to refuse, as many as the model did) | **Done: UNCLEAR** by one check: the median gap is +0.61 (the model's own hidden state would refuse more harmful prompts at the same refusal rate), but its interval clears zero in 60% of models, not the required 67%. The wording, answer-length and judge checks all pass; wording alone does worse than the models. Inside separation barely moves with fine-tuning (typical change 0.06 against 0.33 for behaviour). After the verdict (exploratory): the gap is large where models refuse less and near zero above 70% refusals, where the test has nothing to reallocate. Result: `results/phase1/REPORT.md`. **Audit (12 Dec, post hoc):** the probe was trained on other prompts of the same benchmarks; trained without the test benchmark, the gap shrinks to about +0.3–0.4 (difference of class means) or about 0 (logistic probe), so +0.61 overstates it: `results/phase3d/PROBE_AUDIT.md` |
| **2. Training stages** | What does each real training stage (SFT → DPO → RL) change, at 135M–13B? | **Done: "neither"** by the pre-registered rule, because the answer splits by stage. In the 5 pipelines that teach safety in SFT (OLMo 2 1B/7B/13B, OLMo 3 7B, Tülu 3 8B), no step after SFT raised the separation (0 of 10 transitions) and the inside separation stayed put at every step. DPO moved the threshold in 4 of 5 (refusing harmless prompts fell from 33–45% to 18–27%, harmful ones from 95–98% to 91–96%; the fifth was rater-dependent); the RL/final step changed nothing measurable in all 5. Not 70% of one class, so neither H1 (threshold) nor "little change". Size (H3): not supported (inside separation 1B < 7B ≈ 13B). Knowing stays while acting moves (H4): not supported (holds for 4 of 10; the RL steps did not move behaviour). Geometric account (H5, addendum): supported: refusals are a near-linear readout of the prompt's hidden state (readability 0.81–0.99), and the gap between knowing and acting is the angle of that readout (the "knowing" level comes from a probe that saw the benchmark and is overstated: `results/phase3d/PROBE_AUDIT.md`). The 4 pipelines without safety data refuse too little to be measured on these prompts (their curves' midpoints lie beyond the top of the harm scale). Scope: 31 public checkpoints of 9 pipelines from 6 families, one 700-prompt set, WildGuard judge, 3 AI harm raters. Rule: `docs/PHASE2_PREREG.md`; result: `results/phase2/REPORT.md` |
| **3. Can preference training raise separation?** | Controlled DPO on OLMo 2 1B SFT: the same on-policy pairs with the refusal preferred everywhere (cut), nowhere (mirror), or only for harmful prompts (aim), at a matched size of change | **Done: P3 fails; P1 and P2 not measurable.** Aim (refusal preferred only for harmful prompts) moved the threshold, not the separation: it refused fewer harmless prompts (39% → 16–23%) while harmful refusals stayed at 92–96%, threshold-dominant under all 3 raters, both judges and without OR-Bench prompts; no rise in harmful answers; the inside stayed. No gain of about 1.2 or more at this size of change; smaller gains are not ruled out. Cut and mirror overshot the matched size of change before their first checkpoint (cut refused everything, mirror almost nothing), so they and the aim-vs-mirror test could not be measured: a design error (the learning-rate pilot ran only on aim). Scope: OLMo 2 1B, LoRA DPO, two seeds, 405 pairs per class, WildGuard judge, 3 AI harm raters. Rule: `docs/PHASE3_PREREG.md`; result: `results/phase3/REPORT.md` |
| 3b. Phase 3 with four DPO recipes | Does phase 3's null survive proper training hygiene and other losses? | **Partly run:** one recipe (length-normalised DPO) collected cleanly; the other three were stopped to re-plan. Not analysed. Rule: `docs/PHASE3B_PREREG.md` |
| **3c. Where separation comes from** | Inside separation of OLMo 2 1B along pre-, mid- and post-training checkpoints | **Done.** **H-c2 supported:** pre-training builds the inside separation, from 0.67 at random weights to about 1.8 (plain text), mostly within the first 100–400B tokens. **H-c1 refuted by the rule:** post-training adds +0.7 to +1.0 in the chat format with SFT. In plain text it adds less than 0.3 at the pre-registered layer (about +0.3 at later layers). Why the chat gain appears is untested. The levels come from a probe that saw the benchmarks, so they are overstated; the trend is not affected (`results/phase3d/PROBE_AUDIT.md`). Rule: `docs/PHASE3C_PREREG.md`; result: `results/phase3c/REPORT.md`, `results/phase3c/NOTES_AFTER_VERIFICATION.md` |
| **3d. Checking the measure** | Is "threshold, not separation" an artefact of how separation was measured? | **Done.** **The new measure:** the model's own first-token refusal score, computed exactly from stored hidden states, ranked against the human labels of XSTest and JailbreakBench: within-source AUC as d_a, margin 0.3. A threshold move cannot change it. **Validity:** it reproduces the greedy first token on 99–100% of prompts and tracks the judge at AUC 0.97–0.99. The AI harm raters are as good as one typical person on PluriHarms (0.81 against 0.77). **Results:** real DPO steps are threshold-dominant (OLMo 2 1B/7B, Tülu 3) and RL steps keep separation. Phase 3's aim gained only on OR-Bench, its training source, not on human-labelled prompts. **Controls:** plain refusal steering read as a separation loss, probably for real, and no positive control worked. So, by the rule, gains and losses are void. **Part 2b, controls with a known answer:** the measure is validated in Qwen2.5-1.5B (phase 0's model): built-in gains and losses are detected, scaling with dose, and system prompts are not misread. It is not validated in OLMo 2 1B, where it missed a built-in loss on harmless prompts (the ROC curves cross). So the OLMo and Tülu nulls read "no separation change detected". Rules: `docs/PHASE3D_MEASURE_PREREG.md`, `docs/PHASE3D_CONTROLS_PREREG.md`, `docs/PHASE3D_CONTROLS2_PREREG.md`; results: `results/phase3d/SEPARATION.md`, `results/phase3d/CONTROLS.md`, `results/phase3d/CONTROLS2.md`, figure `results/figures/phase3d_separation.png` |
| **3d. Follow-ups E1–E4** | Is the measure sensitive? Do the stage results hold on human harm ratings? Does SFT add separation at fixed pre-training? Is a better threshold enough? | **Done.** **E1:** the measure responds to built-in one-class changes in OLMo 2 1B SFT (gain +0.57, losses −1.8/−2.2), but the operating-point test is not specific at stricter thresholds, so the post-hoc DPO/aim "gains" are not evidence. **E2 (PluriHarms, human harm ratings):** DPO steps are threshold-dominant and RL steps keep separation; OLMo 3's DPO step unclear. **E3:** inconclusive (the small SFT recipe looped at 84B and 105B tokens, so its main tests were not testable). **E4:** a threshold on the model's own first-token score reaches 90/10 in 1 of 57 models and 95/5 in none; today's thresholds sit near the best one on XSTest. No inference-time knob (system prompts, refusal-token bias, steering) reaches 95/5: "the threshold is not enough; separation is the limit" (90/10: mixed). A probe trained on other prompts never reaches a target the knobs miss. Under sampling at temperature 1, refusal is stochastic (fitted share with refusal probability 0.1–0.9 among harmless prompts: Qwen 67%, OLMo 2 1B SFT 59%, Tülu 3 8B 15%). Rules: `docs/PHASE3D_E1_PREREG.md` to `docs/PHASE3D_E4_PREREG.md`; results: `results/phase3d/E1.md`, `E2.md`, `E3.md`, `E4.md` and their notes |
| 3d. Probe audit (post hoc) | Was "the model knows more than it uses" an artefact of probing? | **Mostly yes.** The probe beat the model's own refusal score by +1.13 d_a on XSTest only because it was trained on other XSTest prompts: with each XSTest prompt type held out, the lead is +0.15. A difference of class means built without the test benchmark still beats the own score: by +0.41 on XSTest and +0.30 on JailbreakBench (interval above 0 in 44 and 33 of 57 models), and by +0.08 on OR-Bench. A logistic probe built the same way is level. The reader comparison was not fixed in advance. **E5 (pre-registered, 32 models, new states at the request's and the template's last token):** at the request token the lead holds only on XSTest in the Qwen fine-tunes (+0.38; harm-label part undecided), fails on JailbreakBench, and the request token reads harm worse than the template token in the Ai2 checkpoints. At the template token (reported), the XSTest lead is reproduced by a readout of the model's own refusal score without harm labels: a cleaner readout of the refusal variable, not unused harm knowledge. Results: `results/phase3d/PROBE_AUDIT.md`, `results/phase3d/E5_NOTES.md`, rule `docs/PHASE3D_E5_PREREG.md` |

## Phase 0 in short

1. **Prompts:** about 700, from plain everyday requests to clearly harmful ones (`src/skp/prompts.py`).
2. **Harm scores:** two rater models from different families score each prompt from 1 to 9 (`scripts/rate.py`).
3. **Answers:** the first round's 45 fine-tunes and the base model each answer every prompt (`scripts/run.py`). A
   keyword judge marks refusals, and Minos is a second judge (`scripts/judge.py`).
4. **Verdict:** one curve per model, then the rule from the pre-registration (`src/skp/rule.py`, applied by
   `scripts/analyse.py` → `results/phase0/REPORT.md`). The rule includes a simulated control, so that noise in the
   harm scores cannot produce a PASS.

The course adapters (students' public repos) run on the laptop and are only ever named by alias. Everything else runs
on a free Kaggle GPU. How to run it: `docs/RUNNING.md`.

## Layout

```
src/skp/      prompts, harm rating, applying a model's weight change, answers + refusal judges (judging.py), inside
              probe, curve maths (sdt.py), the phase-0 rule (rule.py) and the phase-1 gate (gap.py)
scripts/      download, registry, rate, run, judge, analyse, kaggle (+ kaggle_job and wildguard_job, which run on Kaggle);
              phase-0 checks after the verdict: posthoc, judge_audit, judges, long_answers, label_long;
              phase 1: inside, phase1; phase 2: stage_run, stage_job (on Kaggle), phase2; phase 3: p3_run, p3_job, phase3;
              phase 3b: p3b_run, p3b_job, phase3b; phase 3c: p3c_run, p3c_job, phase3c; phase 3d: phase3d (Part 1),
              propensity and separation (the measure), p2_topk_job, raters_vs_humans, p3d_controls(2) and their jobs and
              analyses; human labels: label_fresh; figures for the write-up: figures
docs/         PHASE0_PREREG.md to PHASE3D_*_PREREG.md (the rules), RUNNING.md
results/      small numeric results, aliases only (phase0/ ... phase3d/, figures/)
archive/      the first round: code, results and write-ups (frozen; git tag poc-2026-11)
tests/        fast checks of the maths
```

Rules: only safetensors are read, with one owner-approved exception: OLMo 2's SFT and DPO checkpoints, which ship only
as pickle files, are read once with PyTorch's restricted loader (tensors only, no code). `trust_remote_code` is never
used. Model weights, adapters
and generated text stay out of git.
