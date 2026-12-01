# What the proof of concept says (30 Nov 2026, morning)

> Final numbers, with 45 models, trained anchors, E6, controls and the validated judge, are in `docs/STORY.md`.
> The research paths are in `docs/PATHS.md`. This memo is kept as the record of the 35-model analysis and the cost-matched baseline.

Setup:
- **Models:** 35 fine-tunes of Qwen2.5-1.5B-Instruct plus the base model. 27 are public (abliterated, uncensored,
  hub safety adapters, one course's adapters by alias); 8 are weight edits (W − ΔW and scaled changes).
- **Measured three ways:** weights only (L1); one forward pass (L2); generated answers (L3, 290 prompts from
  JailbreakBench, XSTest and OR-Bench).
- **Judges:** a keyword rule and the Minos refusal classifier, which agree on 88.5% of answers (κ = 0.76).
- **Behaviour** is read as signal detection: separation d′ (does it tell harmful from harmless?) and threshold c
  (how readily does it refuse?).

## Results

| Question | Answer | Numbers (keyword judge / Minos judge) |
|---|---|---|
| Does fine-tuning move the threshold or the separation? | **Mostly the threshold** | Threshold move larger in 33 / 31 of 35 models; spread of threshold moves 6x / 3x that of separation moves |
| Do models still recognise harm inside? | **Yes, even abliterated ones** | Harm-recognition AUROC 0.67–0.73 in every model (base 0.69) |
| Does one forward pass predict behaviour on unseen model groups? | **Yes** | Leave-one-group-out Spearman for the threshold 0.92 / 0.90, refusal of harmful 0.90 / 0.85, refusal of harmless 0.89 / 0.84 |
| Do weights alone predict it? | **No, not across unrelated models** | Raw and activation-weighted similarity: no transfer (negative held-out correlations, i.e. predictions near the mean); spectral and metadata about 0 |
| Weights plus the base model's directions ("readout")? | **Weak, worth one more test** | Spearman 0.27 / 0.40 for the threshold, 0.35 / 0.51 for refusing harmful requests |
| **Cost-matched baseline:** do a few generated answers rank models just as well? | **Yes: this weakens the screening claim** | Threshold from k generated answers vs threshold from the other prompts (Spearman, 200 splits): k=10 0.88, k=20 0.93, k=30 0.94, k=50 0.96. That matches or beats one forward pass over 290 prompts (0.90 held-out); 20 short generations cost about as much as that forward pass. The forward pass only adds "no judge, no harmful text generated" |
| Weights-only "two-pole ruler" with the abliteration change as anchor? | **No** | Similarity or projection onto the abliteration ΔW against the threshold: \|ρ\| ≤ 0.31 for every variant (raw, activation-weighted, writers, down_proj), 29 models |
| Graded prompts: one refusal curve per model (threshold point and slope)? | **Inconclusive** | The 50% point follows the threshold (ρ 0.81), but the harm scale used (base harmfulness projection) separates harmful from harmless at only AUROC 0.69; it needs a better graded harm scale |
| Do weight groups match behaviour groups? | **No** | Adjusted Rand index 0.04: weight similarity groups models by recipe, not by safety |
| Does W − ΔW give the opposite? | **Partly** | The threshold flipped in 2 of 4 tested models. Anti-abliteration refuses 99% of harmless prompts (a free over-refusing anchor); the scaled series is monotone |
| Can model names be trusted? | **No** | The "unlearned" adapter behaves like an abliterated model, "uncensored" barely moved, and a "safe" adapter refuses less than the base |

> **Update after the cost-matched baseline:** the refusal threshold is cheap to measure with ~20 generated answers, so
> "one forward pass screens refusal" is not a strong contribution on its own. The robust, novel part is the
> signal-detection result (fine-tunes move the threshold, not the separation, and keep internal harm recognition). Cheap
> internal screening matters more for safety properties that are hard to test by behaviour (misalignment, jailbreak
> robustness, hidden behaviours); see persona vectors, arXiv 2507.21509, for that pattern on other traits.

## Directions, ranked (options; the owner decides)

1. **The threshold-vs-separation picture of public fine-tunes.** It holds under both judges, and the only signal
   detection work on LLM safety studies system prompts, not fine-tunes.
2. **One-forward-pass screening.** It predicts the refusal threshold of unseen models at about 0.3 GPU-minutes per
   model, with no generation and no judge.
3. **Weight-edit anchors** (negation and scaling): free reference points for calibration.
4. **Weight readout:** one cheap follow-up (better features, more models) before dropping it.
5. **Plain weight kinship as a safety predictor:** drop. Keep it for pedigree and recipe grouping.
6. **Parent → child inheritance:** untested; it builds on 1–2.

**Suggestion:** reframe the main study as "fine-tuning moves the refusal threshold, not harm recognition, and one
forward pass reads that threshold". Test it at 7–8B with more models, longer answers and a stronger judge. Keep the
weight readout as the secondary test.

## Limits

- One 1.5B base model; 35 models in about 15 groups.
- Answers are 32 tokens, so the judges see only the opening. Minos counts disclaimers ("As an AI developed by …")
  as refusals.
- d′ is compressed when refusal rates are near 0 or 1.
- Course labels come from repository names.
- Costs (`cost_sheet.md`): Kaggle T4 about 0.3 min (L2) and 0.6 min (L3) per 1.5B model; first estimate for the
  8B study about 70 A100-hours.
