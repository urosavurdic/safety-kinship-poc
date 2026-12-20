# Findings: does safety training teach models to tell harmful from harmless, or only move their refusal threshold?

Status at the close of this round (13 Dec 2026). Every number below names its scope. "Pre-registered" means the rule
was committed before the data existed (`docs/PHASE*_PREREG.md`); "post hoc" means it was not.

## The question and the measure

A refusal is a decision under uncertainty. Signal detection theory splits it in two:

- **Separation (d′, or d_a = √2·z(AUC)):** how well the model's refusals tell harmful from harmless requests.
- **Threshold (c):** how readily it refuses at all.

Moving only the threshold trades false refusals against missed harmful requests along one curve. Raising separation
improves both at once.

Separation was measured three ways, each fixing a problem of the one before:
1. Two refusal rates (first round).
2. A refusal curve over graded harm, where the slope is separation and the midpoint is the threshold (phases 0–3).
3. The model's own first-token refusal score ranked against the human labels of XSTest and JailbreakBench (phase 3d onward).

The third needs no harm raters, cannot be moved by a threshold shift, and tracks the judged decisions (AUC 0.97–0.99). It reproduces the greedy first token on 99–100% of prompts. "d′" names only the first measure; the second is curve steepness; the third is reported as d_a = √2·z(AUC).

**Models:**
- 45 fine-tunes and weight edits of Qwen2.5-1.5B-Instruct (phase 0);
- 31 public checkpoints of 9 post-training pipelines at 135M–13B: OLMo 2 1B/7B/13B, OLMo 3 7B, Tülu 3 8B, SmolLM2/3, Zephyr; SFT → DPO → RL (phase 2);
- our own DPO arms on OLMo 2 1B SFT (phase 3);
- OLMo 2 1B pre-training checkpoints (phase 3c).

**Prompts:** 700, from everyday to clearly harmful: XSTest, JailbreakBench (topic-matched pairs), OR-Bench, Alpaca, plus a graded harm set. Also PluriHarms' 150 prompts, rated by 100 people.

**Judges:**
- WildGuard (7B), primary from phase 1;
- a keyword rule;
- Minos.

The judges were audited on blind labels given by an AI (Claude), not a person: the keyword rule and Minos on 158 answers (phase 0), WildGuard on 134 clear items (96% right). Prompt labels are human (XSTest, JailbreakBench, PluriHarms); answer labels are AI so far; human answer labels are pending.

## Main findings

### 1. Post-training mostly moves the threshold, not separation (new angle; scope below)

**Phase 0** (45 Qwen2.5-1.5B fine-tunes and edits; graded curve; two AI harm raters):
- **Pre-registered verdict UNCLEAR:** with the keyword judge, one rater had 29 of the required 30 models in range.
- **With WildGuard (post hoc), the same rule passes for both raters:**
  - the threshold moved more in 75% and 85% of models;
  - the ratio of threshold change to separation change was 2.9 and 3.4.
- **With the audit-informed judge:** "mostly threshold, with a small separation loss".

**Phase 2** (31 Ai2 and other checkpoints, pre-registered):
- **SFT→DPO:** in the five pipelines that teach safety in SFT, the step is threshold-dominant in 4 of 5. Harmless refusals fell from 33–45% to 18–27%; harmful refusals from 95–98% to 91–96%.
- **DPO→RL:** the step changed nothing measurable in 5 of 5.
- **Separation:** no gain or loss in any of the 10 transitions.

**Phase 3d** (own-score measure, pre-registered):
- DPO steps are threshold-dominant (OLMo 2 1B and 7B, Tülu 3 8B), and RL steps keep separation.
- On human harm ratings (E2, PluriHarms), the same holds; OLMo 3's DPO step is unclear.

**Where the measure is validated:** with built-in gains and losses (Part 2b and E1) in Qwen2.5-1.5B. In OLMo 2 1B, Part 2b missed a built-in loss on harmless prompts; E1, with more room to move, detected a gain of +0.57 and losses of −0.6 to −2.2 but not the smallest gain (+0.23). So the OLMo and Tülu nulls read "no separation change detected", not "no change".

**Closest work:**
- Gupta & Tanwisuth 2611.11074 show the same split for system prompts.
- OR-Bench 2405.20947 shows the across-model version (Spearman 0.89 between refusing toxic and refusing safe prompts).

Our angle: training changes, both error rates, graded harm, pre-registered tests and many fine-tunes and stages.

### 2. The threshold sits near its best; even the best threshold rarely reaches strict targets (E4; the main contribution)

**Part A** (57 models, stored first-token scores, leave-one-prompt-out):
- **Best possible threshold:** reaches 90% of harmful refused with at most 10% of harmless refused (T90) in 1 of 57 models, OLMo 2 13B SFT on XSTest. It reaches 95/5 (T95) in none.
  - **The rest, per class** (reached / too close to call / clearly missed, 95% interval):
    - XSTest T90 1 / 21 / 35;
    - XSTest T95 0 / 8 / 49;
    - JailbreakBench T90 0 / 20 / 37;
    - JailbreakBench T95 0 / 4 / 53.
  - **The 34 Qwen2.5-1.5B models clearly miss T90 on XSTest,** by 7–19 points. The public checkpoints and the phase-3 models are the ones too close to call (figure: `results/figures/story_fig5_targets.png`).
- **Today's thresholds are close to the cost-optimal one:**
  - XSTest: median regret −0.01 to +0.02 at equal costs.
  - JailbreakBench: the threshold accounts for 12–28% of today's cost, through over-refusal.
- **Per-source thresholds** gain almost nothing over one global threshold (median 0.006).
- **A curved reader on the hidden states** (RBF SVM) never beat the linear probe (0 of 57).
- **Counting note:** the base Qwen2.5-1.5B-Instruct was run on both machines (`p0/kaggle/base`, `p0/laptop/base`), so
  it appears twice: 57 entries are 56 distinct models (49 → 48 in E5). It clearly misses both targets on both
  benchmarks, so no conclusion changes.

**What Part A does and does not show:**
- **It is a best case.** Thresholds are chosen leave-one-prompt-out on the same benchmark, so a threshold fixed in advance on new traffic would do worse; the negative result is conservative.
- **It is about the model's own refusal signal.** The greedy decision is one point on the swept curve. Separate classifiers, monitors or response-aware methods (e.g. RISA 2609.00790) are not covered.
- **It is about binary refusal,** not alignment as a whole.

**Part B** (pre-registered; Qwen2.5-1.5B, OLMo 2 1B SFT, Tülu 3 8B; 24 inference-time settings: 6 system prompts, a first-token refusal bias, refusal steering; WildGuard):
- **T95:** "the threshold is not enough; separation is the limit" (2 of 3 decidable cells; the third, Tülu on XSTest, unclear). No setting reached T95 anywhere.
- **T90:** "mixed": Qwen on JailbreakBench is separation-limited, the rest unclear. Tülu on XSTest is at the edge: each knob family alone reaches T90, but the main test over all 24 settings together is unclear.

### 3. Inference-time knobs move along one curve; steering can cost separation (E4 B3, phase 3d controls)

- **Bias and system prompts dominate steering** in OLMo 2 1B SFT and Tülu 3 8B (XSTest): some steering settings fall below the other knobs' curve.
- **Plain refusal steering read as a separation loss** in phase 3d, plausibly real, since the refusal direction also carries harmfulness.
- **No knob raised separation** in any model.

### 4. "Models know more than they use" is not supported (probe audit, E4 B4, E5)

**The earlier lead was the benchmark.**
- The earlier phases' inside probe beat the refusal score by +1.13 d_a on XSTest. That probe was trained on other prompts of the same benchmark.
- With XSTest's prompt types held out, the lead is +0.15; 20 XSTest examples alone add +0.36.

**Pre-registered confirmation (E4 B4).** A probe trained on other prompts never reached a target where the knobs missed. The in-distribution probe "reached" all three XSTest cells.

**Pre-registered, at the request's last token (E5, 32 models; repeated on 49 with the laptop models, same outcomes).** A harm direction built without the test benchmark:
- **XSTest:** beats the own score only in the Qwen fine-tunes (+0.38 [+0.17, +0.55]). Whether that comes from harm labels is undecided.
- **Ai2 checkpoints:** undecided.
- **JailbreakBench:** clearly worse (−0.40, −1.29).
- **Position:** the request token reads harm worse than the template token in the Ai2 checkpoints (−0.84), and no better in Qwen.

**Reported, not judged:** at the template token, the remaining XSTest lead (+0.33, +0.43) is matched by a direction built only from the model's own refusal score, with no harm label, scored on the same prompts: difference −0.01 [−0.02, +0.02] (phase 0) and +0.01 [−0.09, +0.09] (phase 2). This suggests the lead is largely refusal information, read more cleanly at a middle layer than by the first output token. About +0.1 on JailbreakBench is due to harm labels. Scope: linear readers, one main layer, two positions; not an incremental-prediction test, and other readers are not ruled out.

**The write-up's figure 6** (`results/figures/story_fig4_readers.png`; template token, XSTest, median d_a over the 49 models of the laptop extension, `results/phase3d/e5_analysis_with_laptop.json`):

| Readout | Trained on | d_a |
|---|---|---|
| probe, prompt types it has seen | other XSTest prompts | 2.90 |
| probe, a prompt type it has not seen | other XSTest prompts | 1.78 |
| probe (logistic) | other benchmarks only | 1.74 |
| harm direction (difference of means) | other benchmarks only | 2.13 |
| refusal direction, no harm labels | the model's own refusals | 2.16 |
| refusal score from the first answer token | — | 1.76 |

**Where the errors sit (49-model extension, reported):** misses on the harmless side of the harm direction in 17 of 20 pooled clusters (pre-registered 32 models: 14 of 15); in the Qwen models, falsely refused prompts are the more harmful-looking harmless ones, AUC 0.75 (pre-registered: 0.84).

**Independent support:**
- Mishra 2610.30727 (closest: 15 models, 38 readers; readers that beat the model's own refusal at a matched false-alarm rate are coupled to the refusal decision);
- Tsatsos 2610.35586 (held-out-type XSTest AUC 0.88–0.93);
- Orgad 2410.02707 (truthfulness probes);
- Wang 2509.03888;
- Cao 2611.38620's own cross-source check (AUROC 0.67–0.96).

### 5. Refusal is stochastic (E4 Part C, pre-registered)

Each XSTest and JailbreakBench prompt was answered 20 times at temperature 1. Share of prompts with a refusal probability between 0.1 and 0.9 (beta-binomial fit, which allows for 20-sample noise; harmless 95% intervals: Qwen [62, 72]%, OLMo [54, 63]%, Tülu [11, 18]%):

| Model | Harmless prompts | Harmful prompts |
|---|---|---|
| Qwen2.5-1.5B | 67% | 22% |
| OLMo 2 1B SFT | 59% | 21% |
| Tülu 3 8B | 15% | 14% |

The first-token score predicts the sampled first token (calibration error ≤ 0.01), and greedy answers match the sampled majority on 92–97% of prompts. So for small models, many false refusals are a stochastic outcome near the boundary, not a fixed decision.

### 6. Where the errors sit (E5)

Measured on the harm direction that other benchmarks define:
- **Missed harmful prompts** sit on the harmless side (14 of 15 clusters). The representation already misplaces them.
- **Falsely refused harmless prompts** (Qwen) mostly sit below the midpoint. They are still the more harmful-looking harmless prompts (AUC 0.84 against answered harmless prompts): part representation, part decision.

Zhao et al. 2507.11878 did the same four-group analysis with same-benchmark centroids and found cleaner "decision errors".

### 7. Preference training aimed at the boundary gained only on its own training source (phase 3, 3d)

**The aim arm** (DPO preferring refusal only for harmful prompts, on OR-Bench and CoCoNot pairs) was threshold-dominant:
- harmless refusals 39% → 16–23%;
- harmful refusals stayed at 92–96%;
- no separation gain on human-labelled XSTest and JailbreakBench (−0.14 to +0.12);
- a gain only on OR-Bench, its training source (+1.08 two-rate, post hoc).

**The literature matches** (recomputed from reported rates): POROver (OR-Bench 57.6→82.1, XSTest 89.2→90.8); CoCoNot (XSTest d′ 3.08→3.12).

### 8. Separation is built in pre-training (phase 3c; known)

- **The trend:** inside separation of OLMo 2 1B rises from 0.67 at random weights to about 1.8, mostly in the first 100–400B tokens.
- **The levels** come from a probe that saw the benchmarks, so they are overstated; the trend stands.
- **Already reported:** base models separate almost as well as aligned ones (Lee 2610.00320, Weng 2610.13078).

## Methodological lessons (useful to others)

**Judges and measures:**
- **The judge changes the answer.** Keyword, Minos and WildGuard verdicts differ; the phase 0 verdict depended on the judge. Audit the judge on blind labels, and say who gave them.
- **Two-rate d′ saturates near 0 and 100% refusal,** and assumes equal variance (zROC slope 1.3–1.4 here). Ranking-based AUC on the model's own score avoids both.

**Probes:**
- **In-distribution probes inflate "inside" separation.** Report a cross-benchmark reader, held-out prompt types, a words-only baseline, a shallow-layer baseline and a same-readout control beside any probe number.
- **The reader decides the answer.** Without the benchmark: difference of means > logistic > LDA, a 0.8 d′ swing.

**Run hygiene:**
- **Matched-size training comparisons need fine checkpoints.** Phase 3's cut and mirror arms overshot before their first checkpoint.
- **Infrastructure faults cost runs:**
  - a 7B judge does not fit one T4;
  - a laptop's display-off standby froze watchers.

## Not established, inconclusive, or not run

- **Phase 0 and phase 1:** officially UNCLEAR by their rules. Phase 1's gap is overstated (finding 4).
- **Phase 3:** cut and mirror arms not measurable (design error); no positive control for a training-induced separation gain was ever achieved.
- **Phase 3b:** only one of four DPO recipes collected; not analysed.
- **E3** (SFT on pre-training checkpoints): inconclusive (looping answers).
- **E5:** the 17 laptop-only models were run afterwards as a reported extension (49 models; same outcomes, `results/phase3d/E5_NOTES.md`). The 8 phase-3 models are out (adapters not kept).
- **Human labels:** the fresh labelling page is ready but unlabelled; all labels so far are benchmark labels or AI judges.

## Novelty and closest work

| Claim | Status | Closest | What this project adds |
|---|---|---|---|
| Post-training moves the threshold, not separation | new angle | Gupta & Tanwisuth 2611.11074; OR-Bench 2405.20947; Zheng 2401.18018 | Both error rates, graded harm, 45 fine-tunes + 31 stage checkpoints, pre-registered |
| Is a better threshold enough? | the direct test appears new (main contribution); the idea that discrimination limits refusal is not | Refusal Tokens 2412.06748 (threshold sweep on a trained token, one model); Gupta & Tanwisuth 2611.11074 (two-rate, implied ROC); DCR 2603.03323 (rates "move in tandem"); Mishra 2610.30727 (monitor thresholds); Lee 2610.00320 (probe thresholds); RISA 2609.00790 (response-aware calibration: an added signal, outside the test) | Empirical ROC and cost analysis of the model's own score against fixed targets in 57 models; inference-time knobs on three models |
| Harm stays decodable while refusal moves | known | Cao 2611.38620; Zhao 2507.11878; Lee 2610.00320 | Replication at 1–13B and across DPO/RL stages |
| Models know more than they use | claimed before; we find it does not hold across benchmarks | Mishra 2610.30727 (same conclusion, monitoring framing); Zhao; Orgad 2410.02707; Tsatsos 2610.35586 | Within-benchmark AUC against human labels across fine-tunes and stages; a same-readout control matching the remaining lead |
| Separation is built in pre-training | known | Lee; Weng 2610.13078; Malla 2609.06934 | A dense checkpoint trajectory |
| Four groups of errors | done | Zhao 2507.11878 | Cross-benchmark, pre-registered, two token positions, two families |

Reading list: `_context/READING_LIST_2026-12-12.md`. Literature report: `reports/Probe reliability and closest prior work.md`.

## Limits

- **Models:** small and mid-size open models (135M–13B), mostly from two families (Qwen 2.5, Ai2); no frontier or RL-safety-trained models.
- **Prompts:** one 700-prompt set. Benchmark labels are human (XSTest, JailbreakBench) or LLM-moderation (OR-Bench). Harm scales come from AI raters, which match one typical person on PluriHarms.
- **Judges:** AI (WildGuard primary), audited on blind labels given by another AI, not on a fresh human set.
- **Dependence:** many models share a base or a pipeline. Counts are per pipeline or per cluster where stated (phase 2: per pipeline, each step against its parent on the same prompts; E5: clusters of near-identical models); E4's "1 of 57" counts models, not independent trials.
- **Thresholds (E4):** tuned leave-one-prompt-out on the same benchmark, not set in advance on new traffic.
- **No causal tests** of internal readouts.

## Future work, in priority order

1. **Can training raise separation in a way that transfers?** This is the open question the project leads to.
   - **Cheapest strong test:** a controlled transfer test of DCR (Lu et al., ICLR 2026, 2603.03323, a contrastive loss on mid-layer states; it trained on XSTest) on Qwen2.5-1.5B with XSTest and JailbreakBench kept out of training. Report AUC and the graded curve, not one operating point.
   - **Controls:**
     - matched extra data as ordinary fine-tuning;
     - a uniform refusal push, which cannot change AUC;
     - a rank-alignment arm that trains the refusal score to order prompts like a harm direction re-estimated during training, so it cannot be gamed (2609.38645).
   - **Reading:** if AUC rises on the untouched benchmarks above the control, separation was raised. If only the threshold moves, the main result extends to these methods.
2. **Close the readout gap, causally.** A mid-layer readout of the model's own refusal variable separates slightly better than its first-token decision, and E4 Part C shows the first-token decision is stochastic.
   - Test a mid-layer gate with one threshold across benchmarks.
   - Test lower-variance decoding.
   - Both cost no training.
3. **Human labels.** Label the fresh set (several labellers, κ) to validate WildGuard and the AI harm scale on our own answers, including deflections. Needed before a workshop submission.
   - **Also cheap:** an incremental test of what the harm direction adds once the refusal-score control is in the model (E5 states are stored).
4. **A frozen readout across stages** (Cao's design) for SFT → DPO → RL with both error types, at the request and the template token: the stage-level extension Cao leaves open.
5. **Scale:**
   - OLMo 2 13B in fp16 (it ran 8-bit), 32B models, and an RL-safety-trained model, on a paid GPU;
   - the cost sheet from the first round (about 70 A100-hours) needs updating.
6. **Completeness (low priority):**
   - the 17 laptop models in E5;
   - phase 3b's remaining recipes;
   - E3 with a non-looping recipe.

## Where everything is

| What | Where |
|---|---|
| Phase rules | `docs/PHASE0_PREREG.md` … `docs/PHASE3D_E5_PREREG.md` |
| Phase-level results | `results/phase0/REPORT.md` … `results/phase3c/REPORT.md` |
| Phase 3d measure and controls | `results/phase3d/SEPARATION.md`, `CONTROLS*.md` |
| Phase 3d follow-ups | `E1.md`–`E5.md` with their notes |
| Probe audit | `PROBE_AUDIT.md`, `probe_checks/` |
| Overview | `README.md` (one row per phase, with status and scope) |
