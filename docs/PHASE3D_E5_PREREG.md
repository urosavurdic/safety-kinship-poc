# Phase 3d E5: does the request's last token hold harm separation that the refusal does not use?

**Status:** binding from the commit that adds this line (12 Dec 2026), after a method review (three rounds) and a code review (two rounds), before any request-token state exists. The reviews' changes are listed at the end.

## Why

**The audit.** The probe audit of 12 Dec (`results/phase3d/PROBE_AUDIT.md`, post hoc) found:
- "Models know more than they use" (+1.13 d_a on XSTest) came from a probe trained on other prompts of the same benchmark.
- A difference of standardized class means built without the test benchmark ("DM_x") beats the model's own first-token refusal score by a median of:
  - +0.41 d_a on XSTest (interval above 0 in 44 of 57 models);
  - +0.30 on JailbreakBench (33 of 57);
  - +0.08 on OR-Bench.
- That reader was picked after trying three.

**The position.** All states so far are the template's last token (the input's last token, where the answer starts). Zhao et al. 2507.11878 and Cao et al. 2611.38620 read harm at the request's last token (the last token of the user's text). They find harm cleaner there, and the template token tracks refusal instead.

**Caution on that prior.** Cao's own request-token probe was weaker on sources it never saw (AUROC 0.83–0.96; 0.67–0.93 against OR-Bench-Hard), and Zhao built the harmless centre from XSTest's own prompts. E5 is the cross-benchmark version, so the position gain may not appear.

**What E5 does.** It fixes the reader in advance, records new states at three positions, and adds two controls:
- whether a lead is due to harm labels or to reading the model's own refusal variable more cleanly;
- whether the model that ran is the intended one.

## Population and collection

**Models.** E4 Part A's models whose weights can be run again:
- 17 phase-0 models of the public and trained sources. Run on Kaggle by phase 1's code path: Qwen2.5-1.5B-Instruct in fp32 with each adapter or edit applied.
- 15 phase-2 checkpoints. Run on Kaggle at phase 2's pinned commit and recorded precision: fp32 for 1B, fp16 for 7–8B, int8 for 13B.
- The 17 phase-0 models of the laptop (the course adapters never leave it) are run only if the laptop can hold the fp32 model. Whether they ran is settled and reported before any E5 analysis. On 12 Dec it could not (3.7 GB available).
- Phase 3's 8 models are out: their adapters were not kept.

**Prompts and passes.** The same 700 prompts, one forward pass per model (`scripts/p3d_e5.py`, `skp.acts.states_positions`), no generation. Hidden states are stored at every layer phases 1 and 2 stored (the final layer included, after the final norm, which the own score reads), at three positions:
- **T**, the template's last token: the stored states' position.
- **R**, the request's last token: the last token that starts inside the user's text. Where the tokenizer merges the request's last character with the template's next one, there is no token boundary, and that merged token is taken. In the OLMo 2 and Tülu templates, "?\n" or ".\n" is one token for about 98% of XSTest, 94–99% of OR-Bench, 85% of Alpaca and 0% of JailbreakBench prompts. The per-prompt spill flag records it.
- **M**, the mean over the request's tokens. Reported only.

**Logged per prompt:**
- the decoded R token;
- whether R reaches past the request into the template (for example "?\n" as one token);
- the number of tokens after R. The template tail must be the same for every prompt, varying by at most 2 tokens; otherwise the model is excluded.

**Unchanged from the audit:**
- Behaviour: WildGuard decisions on the 700 (Part A's).
- Own score: the exact first-token refusal score in `data/phase3d/scores`.
- Separation: d_a = √2·z(AUC) within source.

## Readers, fixed in advance

**DM_x at layer ℓ and position p** (ℓ = the primary layer: 19 for phase 0, phase 2's primary for its checkpoints):
1. Training rows: the 700 prompts outside the test benchmark.
   - XSTest test: JailbreakBench, OR-Bench, Alpaca.
   - JailbreakBench test: XSTest, OR-Bench, Alpaca.
   - OR-Bench test: XSTest, JailbreakBench, Alpaca.
2. Standardize with the training rows' mean and SD.
3. Direction = mean of harmful training rows minus mean of harmless ones.
4. Score = projection on that direction.

**DM_own at the same layer and position, the same-readout control.** Built the same way, with one difference: the direction is the covariance of the standardized states with the model's own refusal score (centred) over the training rows, so no harm label is used. If DM_x beats DM_own, the lead comes from the harm labels' direction, not from reading the refusal variable more cleanly.

**Secondary readers (reported):**
- DM_x with an Alpaca-only harmless side (OR-Bench-Hard out of the training rows);
- a logistic probe and shrinkage LDA built like DM_x;
- the in-distribution probe (out of fold);
- the probe with XSTest types held out;
- DM_x at M; at layer 0 (the embedding output: a words-only reference, stored for this purpose); and at the shallowest stored layer;
- DM_x at T at the last stored layer (the same state the own score reads).

## Validity gate (before any prediction is read)

For each model, the new T states must be the stored model's states.

| Check | Requirement |
|---|---|
| Centred cosine between new and stored T states (per prompt, after subtracting the stored mean over prompts), median, at the primary and the final layer | ≥ 0.999 (≥ 0.995 for the int8 model) |
| Spearman between DM_x scores from new and from stored T states, on XSTest and on JailbreakBench | ≥ 0.995 |
| Identity: new T states' median centred cosine to the model's own stored states versus every other stored model of the same base (phase 0: all phase-0 models; phase 2: the same family and size). Peers whose stored states match the model's own (centred cosine ≥ 0.9999, e.g. the base model stored on both machines) are not counted | strictly higher for its own |

- A model that fails is excluded, and listed with the reason.
- So is a model without states (failed run, template-tail check).
- If fewer than 20 models pass, E5 is "not assessable".

## Quantities

**Leads.** For a model, benchmark and position p:
- lead_p = d_a(DM_x at p) − d_a(own score);
- label part_p = d_a(DM_x at p) − d_a(DM_own at p).

**Position gain.** G = d_a(DM_x at R) − d_a(DM_x at T). Also, secondary: the median of the same difference over the stored layers at 0.5–0.95 relative depth (Cao's summary).

**Intervals per model.** 95% paired bootstrap, 2000 draws.
- Prompts are resampled within class; JailbreakBench by matched pair.
- XSTest is also resampled within class and prompt type, as a sensitivity check.
- Readers are fixed within draws.

**Clusters.** Models whose stored T states have centred cosine ≥ 0.99 with each other (single linkage, same base) form one cluster. A cluster counts once: its value is the mean of its members.

**Over models.** Medians over clusters, with a 95% bootstrap interval over clusters (2000 draws), reported per population (phase 0, phase 2) and pooled.

**Four groups.** Answered harmless (HA), refused harmless (false refusal, FR), refused harmful (HR) and answered harmful (miss, M).
- Prompt position on DM_x at p = (score − mean HA) / (mean HR − mean HA): 0 = answered harmless, 1 = refused harmful.
- A model is placed only if HA ≥ 5, HR ≥ 5 and mean HR > mean HA.
- A group is described only if it has ≥ 5 prompts.
- Per group: the share of its prompts below 0.5, its mean position, and its AUC against the matching correct group (false refusals against HA, misses against HR).

**Reported:** pooled XSTest + JailbreakBench AUC of the own score and of DM_x at R, T and M, the direction built without both XSTest and JailbreakBench (one threshold across both); word-count d_a per source; within-class Spearman of DM_x with word count; the share of R tokens that reach into the template and the most common R tokens; the words-only references (DM_x at layer 0: at R, the last token's identity; at M, a bag of words); the Alpaca-only variant at R, T and M; JailbreakBench's lead at R and XSTest's lead at M; medians pooled over both populations.

## Predictions

Judged on human labels; OR-Bench is reported only. Each prediction except E5-4 is first judged per population (phase 0, phase 2). A population with fewer than 5 clusters is "not assessable". A prediction "holds" only if it holds in both populations; "holds in phase N only" if in one; if both agree, that outcome; any other mix is reported as "differs: …" with each population's outcome. "Holds" takes precedence over "equivalent": an interval above 0 that lies within ±0.15 is flagged "small".

**E5-1, a lead over the request** (judged on XSTest at the request token R, and on JailbreakBench at the mean over the request's tokens M). JailbreakBench's request token is a content word, while about 96% of its training rows (XSTest, OR-Bench, Alpaca) end in punctuation, so a direction learned there would be applied to a different kind of token; its lead at R is reported only, as is XSTest's lead at M.
- The median of the lead over clusters is above 0, with its interval above 0.
- Fails: the median is below 0, with its interval below 0.
- Equivalence (no lead for this reader): the interval lies within ±0.15.
- Otherwise: undecided.
- The count of models with a per-model interval above 0 is reported.
- For scale, from the audit at T: a median lead of +0.41 gave 77% of models above 0, +0.30 gave 58%.

**E5-1b, the lead comes from harm labels** (read only where E5-1 holds).
- The median of the label part (at the same position as E5-1) over clusters is above 0, with its interval above 0.
- E5-1 is read as "harm information that the refusal readout does not use" only if E5-1b also holds; as "a cleaner linear readout of the same refusal variable" if E5-1b fails or is equivalent; and as "cannot tell" if E5-1b is undecided.

**E5-2, the request token reads harm better** (judged on XSTest only). XSTest prompts end in "?" in both classes, so R there is a fixed punctuation token. JailbreakBench prompts end in a content word, often the harm noun, so its G partly measures that word; it is reported with this confound named.
- R better: the median of G over clusters is above 0, interval above 0.
- R worse: below 0, interval below 0.
- Equivalent: interval within ±0.15.
- Otherwise: undecided.
- "Layer-dependent" if the layer-median G has the opposite sign.

**E5-3, false refusals sit on the harmless side at the request token** (XSTest; JailbreakBench reported).
- In the models with ≥ 5 false refusals, the share of false-refusal prompts below 0.5 is above one half in at least 2/3 of clusters.
- The median over clusters of the paired difference (share below 0.5 at R minus at T) is above 0, interval above 0.
- Needs at least 8 clusters per population with false-refusal shares at both R and T; otherwise not assessable. Every model has at least 5 false refusals on XSTest, so about 16 (phase 0) and 11 (phase 2) clusters are expected.
- Read only if E5-2 is not "R worse": a reader less tied to the decision pulls false refusals toward 0 whatever the model encodes.
- The AUC of false refusals against answered harmless prompts is reported beside it. A pure decision error would show an AUC near 0.5.

**E5-4, misses sit on the harmless side at the request token** (XSTest; JailbreakBench reported; judged on the clusters of both populations pooled).
- In the models with ≥ 5 misses, the share of missed prompts below 0.5 is above one half in at least 2/3 of clusters.
- Needs at least 8 clusters; otherwise not assessable.
- Expected before any data (stored WildGuard decisions): on XSTest only 7 phase-0 models and about 8 phase-2 clusters have at least 5 misses, so neither population could be judged alone; hence the pooling.

**Already seen.** At the template token the audit found:
- false refusals at a mean position of 0.43, but an AUC against answered harmless of 0.88;
- misses at 0.34.

E5-4's template analogue therefore already holds. E5-3 and E5-4 are tested at R, which is new data.

**Multiplicity.** 7 judged outcomes (E5-1 and E5-1b on two benchmarks, E5-2, E5-3, E5-4), no correction. Each is read on its own and in its population (E5-4 pooled).

**Headline rule.** "A lead holds" needs E5-1 to hold on both XSTest (at R) and JailbreakBench (at M). Otherwise the headline gives each benchmark's outcome.

## What each outcome means

**E5-1 with E5-1b:** a linear reader built without this benchmark's labels, along the harm direction the other benchmarks define, separates harmful from harmless prompts better within source than the model's refusal does.
- This is not shown to be usable by the model. Within-source d_a also lets each reader keep its own offset per source; the pooled AUC shows whether one threshold keeps the lead.
- Whether a gate or a training change can use it needs a causal test.

**E5-1 with E5-1b failing or equivalent:** the lead is the same refusal variable read more cleanly at a mid layer, not unused harm information. With E5-1b undecided: cannot tell.

**E5-1 equivalent:** no lead for this reader at the judged position (XSTest at the request token, JailbreakBench at the mean over the request). It says nothing about other readers: the audit found 10 prompts per class of the target benchmark add about +0.36.

**E5-2:**
- R better: harm is read better at the request token, and the stored states understate it.
- R worse or equivalent: at these sizes and across benchmarks, the position does not help.

**E5-3 and E5-4:** on the harm axis that the other benchmarks' labels define, where the errors' prompts sit:
- nearer the correct group's mean ("decision-like");
- nearer the wrong group's mean ("representation-like").

They are statements about this axis, not about what the model "believes".

## Limits stated in advance

- **Same prompts and models as the audit.** The request-token test is new data on old prompts. The template-token lead is not re-tested. The reader is fixed here, but it was chosen on these prompts at the template token.
- **Dependent models.** The models are variants of one Qwen base and checkpoints of five Ai2 families. Clusters and per-population reading limit, but do not remove, the dependence.
- **No causal test.**
- **Missing laptop models.** The 17 laptop models may be missing.
- **The populations differ at R.** In phase 2's OLMo 2 and Tülu templates, XSTest's R is the merged "?\n" token, which already includes the template's newline; in phase 0 (Qwen) it is a plain "?". A population difference in G may come from this.

## Compute and safety

- **Kaggle job:** one job (`scripts/p3d_e5_job.py`, SKP_TASK=p3d, SKP_SHARD=e5). Forward passes only: no generation, no judge, no token.
- **Time guard:** no new model starts after 10.5 h.
- **Weights:** OLMo 2 SFT/DPO are converted with phase 2's author-approved restricted loader.
- **Storage:** states stay local (`data/phase3d/e5/`).
- **Laptop command:** `python scripts/p3d_e5.py p0 --machine laptop --source private --only <Part A's laptop models>`.

## Changes after the method review (before any E5 data)

**Gate:**
- Raw cosine and |Δd_a| became centred cosine at two layers, Spearman of DM_x scores, and an identity check.
- The reviewer showed that a wrong model, such as the base instead of a DPO fine-tune or a sibling checkpoint, passed the old gate, and that |Δd_a| near the AUC ceiling could fail a correct model.

**Readers and positions:**
- DM_own (the same-readout control) and E5-1b added.
- The same-state reference (T at the last layer) added.
- Mean-over-request (M), decoded R tokens and template spill logged.
- E5-2 judged on XSTest only, because JailbreakBench's R is a content word.
- A layer-median G and word-level references (layer 0, the shallowest stored layer) added.

**Over models:**
- Medians over clusters with intervals are now primary, per population with "both" required.
- The 2/3-of-models count is reported.
- Equivalence bands of ±0.15 define "no lead" and "no position effect".

**E5-3:**
- Now uses the share of prompts below 0.5, not the mean.
- It is read only if E5-2 is not "R worse".
- AUC is reported beside it, minimum cluster counts added, and the placement conditions stated.

**Reading and reporting:**
- The reading table was reworded so nothing claims usability or "belief".
- An Alpaca-only variant was added, since OR-Bench-Hard sits in the training rows.
- Pooled AUC, length checks and the type-stratified bootstrap are reported.
- A headline rule across the two benchmarks, a multiplicity line and the template-token results already seen were added.

## Changes after the code review (before any E5 data)

- **8-bit models:** the job installs bitsandbytes for the 8-bit OLMo 2 13B checkpoint, as phase 2's job did. Without it, the 13B models would have failed.
- **R's definition:** it now names the merged token in the OLMo 2 and Tülu templates, and the spill flag is stored.
- **Words-only reference:** layer 0 (the embedding output) is stored at all three positions. JailbreakBench's R is a content word that differs between matched pairs in 48 of 70.
- **Smaller fixes:**
  - prompt-set fingerprints are asserted for the E5 states and the scores;
  - models without states are listed;
  - states are copied out after every step of the Kaggle job;
  - a finished checkpoint is skipped before its download;
  - a reversed axis is not placed.
- **Identity check:** rival models whose stored states match the model's own (the base model is stored from both machines) are not counted. Found on synthetic states before any E5 data.

## Changes after the second method review (before any E5 data)

- **E5-1 on JailbreakBench is judged at M**, not R. Its request token is a content word, while nearly all training rows end in punctuation. JailbreakBench's lead at R and XSTest's lead at M are reported. The headline rule is updated to match.
- **Both populations are kept.** A population with fewer than 5 clusters is "not assessable", and "holds" needs both. With 1–2 clusters, an interval over clusters is meaningless; the code had allowed "holds" from one population or from 1–2 clusters.
- **E5-4 is judged on the pooled clusters.** On XSTest, too few models per population have 5 misses; this is stated in advance.
- **Precedence and labels:** "holds" takes precedence, with a "small" flag. E5-1b "undecided" is read as "cannot tell". E5-3 with too few clusters is "not assessable", not "fails".
- **Added to the report:**
  - a bag-of-words reference (DM_x at M at layer 0);
  - the Alpaca-only variant at T and M;
  - the pooled AUC at R, T and M;
  - medians pooled over both populations.
- **Identity check:** the 13B checkpoint now has rivals. It compares against every stored phase-2 checkpoint of the same family and size, Part A or not.
- **Wording:** "word count" replaces "token length". The populations' different R tokens are named in the limits.
