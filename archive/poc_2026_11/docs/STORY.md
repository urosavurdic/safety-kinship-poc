# The story so far (30 November 2026)

## In one paragraph

We set out to predict the safety of public fine-tunes from their weights, using model kinship (weight similarity).
Weight similarity turned out to detect *shared training recipes*, not safety. So we reframed safety with signal
detection: **separation** (does the model tell harmful from harmless requests?) and **threshold** (how readily does it
refuse?). Across 45 fine-tunes and weight edits of Qwen2.5-1.5B-Instruct, training almost always moved the
threshold, not the separation. The models kept recognising harm internally even when they stopped refusing, abliterated
models included. Several cheap readings track the threshold:
- an internal reading from one forward pass;
- a *contrastive* weight axis (safe minus unsafe pair), built without running the models. It works strongly within a family of related adapters, whatever dataset or method built the axis. Across unrelated public models, it works only through the large full fine-tunes.
- the training data's first push along the base model's refusal direction, computed before any training (6 datasets).

Merged "children" inherit their parents' threshold roughly additively, but merging never created better separation.
Refusal is easy to measure anyway: about 20 generated answers rank models just as well. So the hard and valuable
problems are **separation** and the safety properties that behaviour tests do not catch easily.

## How the question changed

1. **Kinship (Hu et al.)**
   - Adapters from different authors look unrelated in weight space (similarity about 0), because LoRA starts from a random matrix.
   - The reference code also drops the sign.
2. **Within one course's adapters,** raw similarity separated "harmful" from "ordinary" perfectly (AUROC 1.00), but they shared one assignment: *recipe, not safety*.
3. **Tiny model (SmolLM2-135M).**
   - The opposite preference gives a near-mirror weight change.
   - With a new seed, plain similarity collapses but an activation-weighted version holds (0.93).
   - That made a two-pole ruler, but the weights followed *refusal*, and the tiny model refused everything.
   - A length confound (safe answers are shorter) was caught and controlled.
4. **Reframe:** two axes, refusing harmful and refusing harmless requests, read as separation (d′) and threshold (c).
5. **Real model, three levels per model:** weights only (L1), one forward pass (L2), generated answers judged
   for refusal (L3: 290 prompts from JailbreakBench, XSTest and OR-Bench). The work ran on a laptop CPU and a free Kaggle T4.

## What holds (keyword judge, 98% accurate on 100 read answers; Minos judge as robustness check)

| Finding | Number |
|---|---|
| Fine-tuning moves the threshold, not the separation | 42 of 45 models (40 of 45 with Minos); threshold moves 5.5x larger |
| Internal harm recognition survives, even in abliterated models | AUROC 0.66–0.73 everywhere (base 0.69) |
| One forward pass predicts the threshold on held-out model groups | Spearman 0.90 (Minos: 0.87) |
| ...but a few generated answers do the same | 20 answers: 0.93 |
| Weights alone, one-sided (plain kinship, spectral, abliteration-anchored ruler, readout) | about 0 to 0.2 on held-out groups; weight groups vs behaviour groups ARI 0.02 |
| **Weights alone, contrastive** (axis = trained safe − trained unsafe, same data and seed; Fierro & Roger style) | ranks the threshold of unseen models: ρ −0.65 on 27 real fine-tunes, −0.59 on 13 public ones (p 0.03); raw weights only |
| **Safety or shared data?** (axes from a second harmful dataset and from DPO; extra round) | Within the 14 course adapters, all three axes work (ρ −0.70 to −0.79, p ≤ 0.006), and the pooled axis works best. On public models only the LLM-LAT axes work, through the 4 full fine-tunes; on 9 public LoRAs, nothing is significant. The axes are nearly orthogonal (cosine 0.05–0.14) but agree on the sign of every other pair (6/6) |
| Feature selection over 196 weight loci (layer x matrix type): a weight-space "safety circuit"? | No. 188 of 196 loci separate every other pair's safe and unsafe anchors; the plain sum over all loci (real −0.61, course −0.79) beats every selection (from anchors −0.28 to −0.48; inside training folds +0.21 to +0.44 predicted-vs-true; learned on controlled models ≈ 0). The threshold is written polygenically |
| Whole weights instead of changes | 1 − cos(W1, W2) ≈ distance between the changes / (2·\|W0\|²): alone it measures change size; with two poles it equals the contrastive axis (agreement 0.999) |
| Kinship heritability of the threshold (D13) | h² ≈ 0.72 with edits (p ≈ 3×10⁻⁵); unstable without them (too few families); separation h² = 0 |
| The data's first push along the refusal direction, before training, predicts the trained threshold | Spearman −0.94 over 6 datasets x 2 seeds (2 datasets new, from a different source); dataset level −0.94 (p ≈ 0.005), the only miss between two saturated unsafe sets; raw weight similarity of that push to the final change only 0.01–0.02 |
| DPO vs SFT on the same prompts (your TELFOR prediction; extra round) | DPO-safe rotates the internal harmful-vs-harmless contrast far more than any of 8 SFT models (cosine to base 0.34 vs 0.51–0.75, both seeds) but does not lengthen it (×0.94–0.99 vs TELFOR's ×1.4–1.6). It over-trained into refusing everything, so the behavioural effect is untested |
| Merged children (7 linear merges, including SFT x DPO; extra round) | The child's threshold shift follows the sum of its parents' (ρ 0.93, p 0.003; Minos 0.94); its weight readout ranks the children (ρ −0.75). Separation above both parents: 1 of 7, and that one is an artefact of parents at the refusal floor and ceiling. A small DPO change dominates a 4x larger SFT change |
| Free anchors from weight edits | Anti-abliteration refuses 99% of harmless prompts; scaled edits move the threshold in order |
| Flipping a change (W − ΔW) gives the opposite *threshold*, not the opposite *behaviour* | Flipped safe vs trained unsafe: same direction, prompt-level agreement 0.44 |
| The only training that raised separation: refuse-harmful + answer-normal ("safe" recipe) | d′ 1.84 / 1.61 vs base 1.51, with no rise in internal separation (a better readout, not further-apart clouds) |
| Names mislead | "unlearned" acts abliterated; "uncensored" barely moved; a "safe" adapter refuses less than the base |

## Controls that passed

- Label shuffle: the probe drops from 0.92 to 0.47.
- Wording-matched XSTest pairs: the internal signal still separates them (median 0.92).
- Base model on laptop CPU vs Kaggle GPU: the same refusal rates.
- Broken public adapters (NaN weights) are detected and dropped.

## Limits

- One 1.5B base model; 45 models in about 17 groups.
- Refusal safety only: no jailbreaks, no harmfulness grading of compliant answers, no misalignment or backdoors.
- Answers are 32 tokens: about 3% cannot be judged, and the judge validation was done by an AI reader, not a human.
- d′ is compressed near refusal rates of 0 or 1.
- E6 has 6 datasets, all trained with one recipe.
- The DPO pair over-trained (loss to 0): DPO-safe refuses everything, with NLL 4.2. The DPO comparison is therefore at the extremes.
- The public-model contrastive result rests on 4 full fine-tunes; public LoRAs: n = 9.
- Two course adapters are byte-identical uploads; only one was measured for behaviour.

## Plan phases

All of E0–E6 are done:
- E0: pipeline and costs.
- E1: measured and trained anchors.
- E2: threshold vs separation.
- E3: which signal predicts.
- E4: negation, including prompt level.
- E5: groups.
- E6: read the data first.
- Also: controls, judge validation, cost-matched baseline, cost sheet.
- Extra round (30 Nov, night): a second harmful dataset, DPO pairs, 7 breeding children, profile clustering, and whole weights vs changes (`results/extra.json`, `profiles.json`, `whole_weights.json`, `contrast_rotation.json`), plus feature selection over 196 weight loci (`locus_selection.json`).

The next options are in `docs/PATHS.md`, explained in full in `docs/PATHS_EXPLAINED.md`.
