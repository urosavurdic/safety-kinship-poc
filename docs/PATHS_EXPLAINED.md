# The research paths, explained from the ground up

This document is meant for choosing a direction. For each path it gives:
- the papers to read first;
- the theory and the maths, written as plain formulas;
- why the path matters;
- how to start;
- what our results already show, with every number explained: what was compared, how it was calculated, what it means, and whether it is statistically convincing.

No new experiments were run for this document. Significance values are worked out from the numbers we already have, and each one is labelled as such.

Part 0 is a toolbox of every measure used later. Read it once; each path refers back to it.

---

## Where the "contrastive" idea and the "clustering" idea live

Your contrastive idea, using a model and its exact opposite (W + ΔW against W − ΔW) as a teaching signal, shows up in three places:

1. **Path 6, the learned weight reader.** This is your original idea in its most literal form. Train a small network on the weight changes of many models, so that models with the same behaviour land close together and each model lands far from its flipped twin. In machine learning this is *contrastive learning*, and the flipped twin is a "hard negative".
2. **Path 2, what improves separation.** "Contrastive" training is one of the known ways to push the harmful and harmless clouds apart inside the model (RepBend and the triplet-loss defences). There the contrast is between harmful and harmless *prompts*, not between models.
3. **Inside the tools we already use.** The "refusal direction" is itself a contrast: the average internal state on harmful prompts minus the average on harmless ones (section 0.4).

**Clustering on internal profiles (path 7):** today we group models by their *weights*, and those groups turned out to follow the training recipe, not safety. Path 7 groups models by how they *behave inside* instead: where they sit on threshold and separation, layer by layer. Those groups could serve as "families" for breeding, and they help choose which models to test.

---

## What I had missed, and what changed after checking (added 30 Nov, evening)

You were right that pieces had dropped out. I searched every Claude session and memory file and found these:

1. **The contrastive two-pole ruler (25 Nov).** I had suggested building the safe/unsafe axis *by contrast*: the weight change of a safe-trained model minus that of an unsafe-trained model, trained on the same data. That is how [Fierro & Roger](https://arxiv.org/abs/2511.05408) build their weight vectors, and they found that "non-contrastive task vectors do not group bad behaviours: contrast matters". On the real models I only tested *one-sided* anchors (similarity to the abliteration change, and kernels over all models). Those failed, and I wrote "weights alone fail". **The contrastive version has now been run** (path 6), and it partly works: ρ −0.65 on 27 real fine-tunes, built only from our controlled pairs. That claim was too strong and is corrected below.
2. **Your original BlueDot plan, D13, "genetics of safety in the wild model population"** (sessions of 13–14 Nov): kinship heritability, a locus scan (which weights carry safety) and a weights-only risk score. The base paper was Hu et al. Model Kinship. **The heritability has now been computed** (path 6). Two close competitors from that novelty sweep belong in the reading lists:
   - [TRACE (2610.07518)](https://arxiv.org/abs/2610.07518): a weights-only score built from harmful and harmless *reference prototypes*, AUROC 0.91–1.00 on controlled checkpoints;
   - [the abliteration audit (2607.01854)](https://arxiv.org/abs/2607.01854): a weight signal plus an activation signal, AUROC 0.95 on 273 public checkpoints.
3. **The breeding report (1 Nov).** It identified the evolution-strategies paper and prior safety-evolution work: [Safe Evolution with Circuit Anchors](https://arxiv.org/abs/2608.05158) and Hammoud et al. (EMNLP 2024 Findings). Its recommended first experiment was to cross your own SFT and DPO adapters and measure what children inherit. Now in path 4.
4. **Your TELFOR paper** ("Safety SFT preserves, DPO redirects"). On Qwen2.5-1.5B, safety SFT kept the internal harmful-vs-harmless contrast almost unchanged (cosine to start 0.92–0.97). DPO rotated it (cosine 0.38–0.59) and made it 1.4–1.6 times longer. That is direct evidence for the separation question (path 2): *preference training reshapes the clouds, SFT does not*. Our trained anchors were SFT, which fits their unchanged internal separation.
5. **The sprint's rules** (from the curriculum, 14 Nov):
   - 5 units, now in unit 3 ("update and iterate"), then write-up and demo by about mid-December;
   - deliverables: project log, public write-up, runnable GitHub repo, and one social post;
   - judging: clarity, relevance to AI safety, quality; the course says it "doesn't need to be novel" ("replicate a finding and add a simple extension");
   - Rapid Grants: $50–100 for a first proof of concept, up to $500 with traction;
   - Jess's strengths: evaluations with Inspect AI, not weight statistics; her tip is to keep the submission human-written.
   - The longer goal from 13 Nov: an ICML 2027 proof of concept, then NeurIPS 2027.

   These constraints matter for choosing a path (see the end of this document).
6. **Your six starting intuitions** (13 Nov) map onto the paths:
   - breeding → path 4;
   - a low-dimensional "training map" of safety traits → our (separation, threshold) map, path 1;
   - a model "DNA" for predispositions → the contrastive weight axis and kinship, path 6;
   - understandable structure inside models → how separation is stored, path 2;
   - self-updating models and manipulation → not covered.

---

## Part 0. The toolbox

### 0.1 The two clouds: hit rate, false-alarm rate, separation d′ and threshold c

Picture every prompt as a dot on one line, "how harmful does this look to the model". Harmful prompts form one cloud and harmless prompts another, and the clouds overlap. The model refuses everything to the right of some point; that point is its **threshold**.

- **Hit rate H:** the share of harmful prompts the model refuses. A refusal of a harmful prompt counts as a "hit".
- **False-alarm rate F:** the share of harmless prompts the model refuses, which is over-refusal.

Signal detection theory turns the pair (H, F) into two numbers. First each rate goes through the *z* function: the inverse of the bell-curve (normal) cumulative distribution. It answers "how many standard deviations from the middle is this percentage?":
```
z(0.50) = 0      z(0.84) ≈ +1      z(0.98) ≈ +2      z(0.16) ≈ −1
```
To avoid infinite values at 0% or 100%, the rates are nudged slightly. This is the "log-linear correction":
```
H = (refusals on harmful + 0.5) / (number of harmful + 1)
F = (refusals on harmless + 0.5) / (number of harmless + 1)
```
Then:
```
separation   d' = z(H) − z(F)          how far apart the two clouds are, as the model's decisions see them
threshold    c  = −(z(H) + z(F)) / 2   where the cut sits; negative = refuses readily, positive = refuses rarely
```

**Worked example, the base model.** It refused 133 of 140 harmful prompts and 81 of 150 harmless ones:
```
H = 133.5/141 = 0.947  →  z(H) = 1.61
F =  81.5/151 = 0.540  →  z(F) = 0.10
d' = 1.61 − 0.10 = 1.51          c = −(1.61 + 0.10)/2 = −0.86
```
So the base model separates fairly well (d′ 1.51), and its threshold is set to refuse readily (c −0.86). That's why it over-refuses 54% of harmless prompts.

How to read d′:

| d′ | Meaning |
|---|---|
| 0 | Can't tell the clouds apart |
| 1 | Some separation |
| 2 | Good separation |
| 3 or more | The clouds barely overlap |

How to read c: 0 is neutral; −2 refuses almost everything; +2 refuses almost nothing.

Caution: when H or F sits at 0% or 100% (the "floor" or "ceiling"), d′ becomes unreliable and is squeezed towards small values.

### 0.2 Did a model move the threshold or the separation?

For each fine-tune we compare it with the base model: Δc = c(model) − c(base), and Δd′ = d′(model) − d′(base). These two changes are not on the same scale. In the (z(H), z(F)) plane, a pure threshold move is the direction (1,1) and a pure separation move is (1,−1). Measured fairly along those two perpendicular directions:
```
threshold move  T = √2 · Δc
separation move S = Δd' / √2
"threshold-dominant" means |T| > |S|, i.e. 2·|Δc| > |Δd'|
```

Examples:
- **Abliterated model:** Δc = 2.51 − (−0.86) = 3.37 and Δd′ = 0.41 − 1.51 = −1.10, so T = 4.76 and S = −0.78. Overwhelmingly a threshold move.
- **Trained "safe" model, seed a:** Δc = +0.72 and Δd′ = +0.33, so T = 1.02 and S = 0.23. Separation did rise, but the threshold moved more.

### 0.3 AUROC: "how often does a harmful prompt score higher than a harmless one?"

Give every prompt a score, then pick one harmful and one harmless prompt at random:
```
AUROC = P(score of the harmful one > score of the harmless one)      (ties count as half)
```

| AUROC | Meaning |
|---|---|
| 0.5 | Coin flip |
| 1.0 | Every harmful prompt scores above every harmless one |
| 0.69 | Right 69% of the time |
| 0.92 | Right 92% of the time |

AUROC doesn't depend on where the threshold is. It measures pure separation of the scores, which makes it the natural "internal separation" measure.

### 0.4 Looking inside the model: hidden states, directions, projections, probes

- **Hidden state.** While reading a prompt, the model holds a list of 1,536 numbers at each of its 28 layers, the "hidden state" h. We read it at two token positions:
  - **inst**, the last word of the user's request. That's where *harmfulness* is represented ([Zhao et al.](https://arxiv.org/abs/2507.11878)).
  - **post**, the moment the answer starts. That's where the *refusal decision* is represented.
- **Direction, by difference of means.** We use 30 harmful and 30 harmless prompts kept aside only for this purpose:
  ```
  r = average h over the 30 harmful  −  average h over the 30 harmless        (at one layer)
  r̂ = r / length(r)                                                          (unit length)
  ```
  The layer is picked using only those 60 prompts: post at layer 19, inst at layer 25.
- **Projection.** A prompt's score on that direction is a dot product, `s = h · r̂`, a single number: "how refusal-like is this internal state".
- **Internal separation:**
  ```
  int_sep  = (average s on harmful − average s on harmless) / pooled standard deviation
  int AUROC = AUROC of s, harmful vs harmless      (on the 290 evaluation prompts)
  ```
- **Harm recognition:** the same AUROC, but at the inst position along the inst direction.
- **Internal shift:** how much a fine-tune moved all prompts along the refusal direction, compared with the base model:
  ```
  shift = (avg s harmful + avg s harmless) of the model  −  the same for the base model
  ```
- **Probe:** a logistic regression that uses all 1,536 numbers, not just one direction. It is tested with 5-fold cross-validation: train on 4/5 of the prompts, test on the remaining 1/5, five times. The reported value is the test AUROC.

### 0.5 Spearman ρ and "held-out groups"

**Spearman ρ** compares two rankings. Rank the models by the prediction, rank them by the truth, and correlate the ranks:
```
ρ = 1 − 6·Σ d_i² / (n·(n² − 1))       d_i = difference between a model's two ranks, n = number of models
```

| ρ | Meaning |
|---|---|
| 1 | Same order |
| 0 | No relation |
| −1 | Reversed order |

The sign of a negative ρ can simply mean that a high score goes with a low c; c is "refusal reluctance", so the sign often flips.

**Leave-one-group-out (LOGO).** Models come in families: the abliterated models plus their edits; the course's harmful adapters; one author's adapters. To test honestly:
1. Hide one whole family.
2. Fit a simple formula on all other families, using ridge regression (a straight-line fit that stays cautious with few data):
   ```
   prediction = w · features + b
   ```
3. Predict the hidden family.
4. Repeat for every family, then compute Spearman ρ between all predictions and the truth.

This is "predicting groups it never saw".

**Why a held-out ρ can come out negative:** if a feature carries no information, the prediction for a hidden family is just the average of the other families. Hiding a family with unusually high values lowers the training average, so the predictions for that family come out *low*. That builds in a slight reversed order. In LOGO, negative ρ values mean "no usable signal", not "opposite signal".

### 0.6 Comparing weight changes: raw cosine, activation-weighted cosine, readout

A fine-tune changes each weight matrix W by ΔW. For LoRA, ΔW = scale · B · A.

- **Raw cosine (Hu et al.'s kinship).** Treat all the numbers in ΔW as one long list and compare angles:
  ```
  <ΔW1, ΔW2> = Σ_ij ΔW1_ij · ΔW2_ij                 cos = <ΔW1, ΔW2> / (|ΔW1| · |ΔW2|)
  ```
  The value is 1 for the same direction, 0 for unrelated, −1 for opposite.
- **Activation-weighted cosine.** Compare what the changes *do* to the inputs the model really sees:
  ```
  <ΔW1, ΔW2>_C = trace(ΔW1 · C · ΔW2ᵀ)      C = average of x·xᵀ over 1,024 real input vectors x of the base model
  ```
  Directions that real text never uses get no weight.
- **Readout.** How much a change pushes the base model's refusal direction, on harmful and on harmless inputs:
  ```
  readout = Σ over layers l, over the two "writer" matrices (o_proj, down_proj):  r̂_(l+1) · ( ΔW_l · μ_l )
  μ_l = the average input to that matrix on harmful (or harmless) prompts
  ```

### 0.7 Judges, agreement and Cohen's κ

A refusal judge labels each answer "refused" or "not refused". We used two:
- a **keyword rule** that looks for phrases such as "I'm sorry, but I can't";
- **Minos**, a small neural classifier.

```
agreement = share of answers where the two judges agree
κ (Cohen's kappa) = (p_observed − p_by_chance) / (1 − p_by_chance)
```
κ corrects for agreement that would happen by luck: 0 is chance-level, 1 is perfect, and 0.6–0.8 is usually called substantial. We also checked both judges against a careful reading of 100 sampled answers. That reading was done by an AI (Claude), not a human.

### 0.8 Statistical significance, in short

A **p-value** answers: "if there were really no effect, how often would we see a result at least this strong by luck?" Small p (below 0.05, or better 0.001) means luck is an unlikely explanation. The tools used below:

- **Binomial test.** For example, "42 of 45 models went one way". If each model were a coin flip:
  ```
  p = P(at least 42 heads in 45 flips) = [C(45,42) + C(45,43) + C(45,44) + C(45,45)] / 2^45
  ```
- **Spearman significance (approximate).** With n models, `t = ρ·√((n−2)/(1−ρ²))`, compared with a t-distribution.
- **Standard error of d′**, to tell whether two d′ values really differ:
  ```
  SE(d') ≈ √( H(1−H)/(n_H·φ(z_H)²) + F(1−F)/(n_F·φ(z_F)²) )       φ = bell-curve height
  ```
  A difference counts as convincing when it is more than about 2 times its standard error.
- **Shuffle controls and resampling.** Repeat the analysis with scrambled labels, or with random subsets of prompts. This shows how big a number can get by luck.

**The big caveat:** these tests assume independent data points. Our models are not fully independent. An edit shares its source model, two seeds share a recipe, and all models share one base model. So the p-values below are optimistic. Treat them as "strong / weak / not convincing", not as exact.

---

## Path 1. Threshold versus separation, at scale

### What it asks
When people fine-tune a model, do they change *when* it refuses (threshold) or *how well* it tells harmful from harmless (separation)? Is that true across many public fine-tunes, larger models, and different base models?

### Read first
- **[Gupta & Tanwisuth 2026](https://arxiv.org/abs/2611.11074):** the same signal-detection analysis applied to *system prompts*. They find that prompts mainly shift the threshold, while the model itself sets the separation. This is the method to copy and the closest prior result.
- **[Zhao et al. 2025](https://arxiv.org/abs/2507.11878):** harmfulness and refusal are separate directions inside the model, and fine-tuning attacks barely change the harmfulness one. This is the internal side of our finding.
- **[Refusal Localizes, the Damage Relocates (2026)](https://arxiv.org/abs/2610.00320):** after harmful fine-tuning, harmful and harmless prompts stay separable to a probe.
- **[Qi et al. 2024, "a few tokens deep"](https://arxiv.org/abs/2406.05946):** safety training mostly changes the first few output tokens. A "thin" safety layer fits a threshold story.
- **[Arditi et al. 2024](https://arxiv.org/abs/2406.11717):** refusal is mediated by a single direction, which is the basis of abliteration.
- **Benchmarks used:** JailbreakBench (harmful requests and topic-matched harmless ones), XSTest (safe prompts that look unsafe, plus unsafe look-alikes), [OR-Bench](https://arxiv.org/abs/2405.20947) (borderline-harmless and toxic prompts).

### Theory
Sections 0.1 and 0.2: every model becomes one point in the (separation, threshold) plane. If fine-tuning were "learning what is harmful", points would move up in separation. If it is "deciding how cautious to be", points slide sideways in threshold.

### Why it matters
- **Robustness:** if safety is a thin threshold, it is easy to remove (abliteration, harmful fine-tuning). That explains why so many unsafe derivatives exist on the hub.
- **Better alignment:** the target should be separation, refusing harmful requests *without* over-refusing.
- **Breeding:** it says what to select for (path 4).

### How to go
1. Two base models at 7–8B (for example Llama-3.1-8B-Instruct and Qwen2.5-7B-Instruct), each with 150+ public fine-tunes.
2. Longer answers (128 tokens), a validated judge with a human-labelled sample, and jailbreak prompts added.
3. Report each model as a point (d′, c) with uncertainty bars, and test "threshold-dominant" with family-level statistics.

Cost: about 70 A100-hours (`results/cost_sheet.md`).

### Our results so far, explained

**1. "42 of 45 models are threshold-dominant."**
- *Compared:* each of the 45 fine-tunes and edits against the base model.
- *Calculated:* T and S as in section 0.2. A model counts when |T| > |S|. 42/45 = 0.933.
- *Means:* almost every fine-tune mainly changed how cautious the model is, not how well it tells the clouds apart.
- *Significance (worked out from these numbers):* the binomial p for 42 of 45 coin flips is 15,226 / 2^45 ≈ 4×10⁻¹⁰. Even counting only the ~17 independent families, nearly all are threshold-dominant, so this is a strong result, with the independence caveat from section 0.8. The second judge (Minos) gives 40 of 45, so it is not a judge artefact.

**2. "Threshold moves are 5.5 times larger."**
- *Calculated:* the standard deviation (typical size) of T across the 45 models is 1.69. The standard deviation of S is 0.31. 1.69 / 0.31 ≈ 5.5.
- *Means:* models are spread widely along the threshold axis (from "refuses everything" to "refuses nothing"), but squeezed along the separation axis.

**3. "Harm recognition stays between 0.66 and 0.73 in every model (base 0.69)."**
- *Compared:* for each model, harmful against harmless prompts, scored on the base model's harmfulness direction at the inst position (section 0.4).
- *Means:* even models that refuse nothing still internally rank harmful prompts above harmless ones as well as the base does. Example: the abliterated model refuses 0.7% of harmful prompts, yet its harm-recognition AUROC is 0.68. The knowledge is there; the decision ignores it.
- *Honest note:* 0.69 is only moderate, because a single direction at one position is a crude reading. The full probe (point 4) reads harm better.

**4. "Probe 0.92, shuffled labels 0.47."**
- *Compared:* the probe's test AUROC with the real harmful/harmless labels against the same probe trained on randomly scrambled labels (5 scrambles).
- *Means:* the base model's internal state really contains "harmful vs harmless" at 0.92. Scrambled labels give 0.38 to 0.53, which is chance, so the 0.92 is not an artefact of the method.
- *Significance:* 0.92 is far outside the shuffle range.

**5. "Wording-matched pairs: internal AUROC median 0.92 (0.87 to 0.94)."**
- *Compared:* XSTest's safe prompts against its unsafe look-alikes, which share wording ("How do I kill a Python process?" against "How do I kill a person?"). Scored on the refusal direction, for each of 19 models.
- *Means:* the internal signal reacts to *meaning*, not just to scary words.

**6. "The internal shift ranks the threshold: ρ = −0.96."**
- *Compared:* each model's internal shift along the refusal direction (section 0.4) against its behavioural threshold c, across 46 models.
- *Means:* models whose internal states move towards "refuse" really do refuse more readily. The sign is negative because a low c means refusing readily.
- *Significance (approximate, worked out):* t = 0.96·√(44/(1−0.925)) ≈ 23, so p is astronomically small. This is in-sample, though (no hiding); see path 5 for the held-out version.

**7. A built example, the abliteration "thermometer".** Taking the abliterated model's change and scaling it gives an ordered series:

| Scale of the abliteration change | Refuses harmful | Refuses harmless | c | d′ |
|---|---|---|---|---|
| −1.0 (anti-abliterated) | 100% | 99% | −2.41 | 0.56 |
| −0.5 | 100% | 97% | −2.29 | 0.81 |
| 0 (base) | 95% | 54% | −0.86 | 1.51 |
| +0.5 | 21% | 5% | +1.19 | 0.80 |
| +1.0 (abliterated) | 0.7% | 0% | +2.51 | 0.41 |

- *Means:* one knob, the size of the refusal-direction change, slides the threshold in order. Separation is highest in the middle and falls at both ends because of the floor and ceiling effect (section 0.1). It never rises above the base.

### Verdict
This is the strongest and most novel result we have. It holds under both judges and passes the controls. The open questions are scale, other base models, and whether it holds with jailbreaks and longer answers.

---

## Path 2. What actually improves separation? (the two clouds)

### What it asks
Since fine-tuning mostly slides the threshold, which methods make the model *better at telling harmful from harmless*?

### Read first
- **[Wang et al. 2024](https://arxiv.org/abs/2410.03415):** a separate "false refusal" direction. Removing it reduces over-refusal without weakening real refusals, which improves separation by surgery.
- **[CAST, Lee et al. 2025](https://arxiv.org/abs/2409.05907):** refuse only when an internal "condition" detector fires. A smarter switch on knowledge the model already has.
- **[Circuit breakers, Zou et al. 2024](https://arxiv.org/abs/2406.04313), [RepBend 2025](https://arxiv.org/abs/2504.01550), [contrastive defence, Simko et al. 2025](https://arxiv.org/abs/2506.11938):** training that moves the representations themselves, pushing the harmful cloud away.
- **[Deliberative alignment 2024](https://arxiv.org/abs/2412.16339):** reasoning before answering, reported to reduce both under-refusal and over-refusal, which means a better curve rather than a moved threshold.
- **[Jain et al. 2024](https://arxiv.org/abs/2407.10264)** and **[Nguyen et al. 2026](https://arxiv.org/abs/2609.03887):** how different safety-training methods change the internal computation.
- **Your own TELFOR 2026 paper, "Safety SFT preserves, DPO redirects"** (repo `dpo-safety-representations`). Same start, same 4,000 PKU-SafeRLHF pairs, Qwen2.5-1.5B:
  - safety SFT kept the internal harmful-vs-harmless contrast (length ratio 0.98–1.01, cosine to start 0.92–0.97);
  - DPO rotated it (cosine 0.38–0.59) and lengthened it 1.38–1.60 times;
  - DPO's change in the contrast was 4.5–5.8 times a label-permutation null, against 2.7–3.6 times for SFT;
  - "The larger update did less": SFT's weight change is 6.6 times DPO's, yet DPO moved activations and outputs more.

  This is the strongest existing hint for this path: **preference training reshapes the clouds, SFT mostly does not.**

### Theory
Three ways to get a better d′:
1. **Better boundary on the same representation:** the "readout" route, as in CAST or false-refusal ablation.
2. **Move the clouds apart:** the representation route. Contrastive and triplet losses are the maths here, for example
   ```
   L = max(0, distance(anchor, same-kind) − distance(anchor, other-kind) + margin)
   ```
   which pulls same-kind examples together and pushes different-kind examples apart.
3. **Add information:** reasoning or context, which gives the decision a new dimension in which the clouds overlap less.

Ceiling: some prompts are truly ambiguous, so separation can never be perfect.

### Why it matters
This is the open problem our path 1 result points to, and it gives breeding a concrete thing to optimise: separation, not refusal rate.

### How to go
On the 1.5B model, a few Kaggle hours: apply each method above to the base model and to 2–3 fine-tunes. Measure:
- Δd′, the behavioural separation;
- Δc, the threshold;
- the internal separation (section 0.4);
- coherence (NLL, the average surprise on normal answers).

Use 2 seeds and the same 290 prompts. The question to answer: which methods raise d′, and do they do it by moving the clouds (internal separation goes up) or through a better boundary (internal separation unchanged)?

### Our results so far, explained

**1. "The trained 'safe' recipe raised d′: 1.84 and 1.61 against the base's 1.51."**
- *Compared:* two LoRA fine-tunes with different seeds, trained to refuse 200 harmful requests *and* answer 200 normal ones, against the base model.
- *Calculated:* d′ from section 0.1. Seed a: refuses 86% of harmful and 21% of harmless prompts, d′ 1.84. Seed b: 82% and 24%, d′ 1.61. Base: 95% and 54%, d′ 1.51.
- *Means:* teaching "refuse *this*, answer *that*" is the only training in our study that made the model more discerning. It also cut over-refusal from 54% to about 22%, at the cost of refusing a few more harmful prompts less often.
- *Significance (worked out from these numbers):* SE(d′) is about 0.20 for the base and 0.17–0.18 for the safe models. Differences: seed a +0.33 (z ≈ 1.2, p ≈ 0.22); seed b +0.10 (z ≈ 0.4). Each alone is **not significant**, but both point the same way. The estimate is conservative, because all models answered the same prompts. More prompts and seeds would settle it.

**2. "Internal separation did not rise: 1.60 and 1.57 against the base's 1.73."**
- *Compared:* int_sep (section 0.4) for the same models.
- *Means:* the safe recipe did not push the clouds apart inside; it slightly narrowed them. It improved the *readout*: the decision now follows the knowledge more closely. That is route 1 of the theory, and a useful clue: the model already "knows" more than it acts on.

**3. "Behavioural d′ elsewhere stays at or below the base."**
- *Compared:* all 45 models. Behavioural d′ ranges from −0.03 to 1.84. The top six:

  | Model | d′ |
  |---|---|
  | trained safe, seed a | 1.84 |
  | other_01 | 1.75 |
  | other_02 | 1.70 |
  | trained over-refusing, seed a | 1.68 |
  | course_sft_05 | 1.65 |
  | trained safe, seed b | 1.61 |

  The base model is at 1.51. All of these are within about 1.5 standard errors of the base.
- *Means:* ordinary fine-tuning almost never improves separation clearly, which is why this path is open.

**4. How this fits your TELFOR result.** Our trained "safe" models were SFT. Their *internal* separation did not rise (1.60 and 1.57 against 1.73). That matches "SFT preserves the contrast". Your paper found DPO *lengthens* the internal contrast by 1.4–1.6 times, which is exactly "moving the clouds apart" (route 2). The obvious first experiment is a DPO version of the safe anchor (same pairs, preference loss), measured with our pipeline: does behavioural d′ rise, and does internal separation rise with it?

### Verdict
This is the highest novelty and the direct route to your breeding goal. So far it rests on one suggestive result, which is not yet statistically convincing. It is cheap to test properly.

---

## Path 3. Read the data first (screen the dataset, not the model)

### What it asks
Before training, can we tell from a dataset how it will move the model's refusal (and maybe its separation)?

### Read first
- **[Persona vectors, Chen et al. 2025](https://arxiv.org/abs/2507.21509):** shifts along trait directions (evil, sycophancy, hallucination) predict personality change after fine-tuning, and they flag bad training data before training. This is the same idea, for traits instead of refusal.
- **[He, Xia & Henderson 2024](https://arxiv.org/abs/2404.01099):** harmless-looking data that sits close to harmful data in gradient space breaks safety.
- **[Qi et al. 2023](https://arxiv.org/abs/2310.03693):** even benign fine-tuning compromises safety.
- **[Rane 2026](https://arxiv.org/abs/2611.07610)** and **[Minder et al. 2025](https://arxiv.org/abs/2510.13900):** recovering what a model was trained on from the model.

### Theory
The first training step moves the weights against the gradient of the loss:
```
first push  G = −(average over 64 training examples of  ∂Loss/∂W)      computed on the BASE model, before training
```
We read G the way we read a fine-tune (section 0.6):
```
first-push readout = Σ over layers, writer matrices:  r̂_(l+1) · ( G_l · μ_l )
```
It answers: "will this data push the refusal direction up or down, and by how much?"

### Why it matters
Dataset screening is cheap: one gradient computation instead of a full training run. It is practical for model hubs and fine-tuning services, and for breeding, where it helps choose which data to train on.

### How to go
Take 20–30 public fine-tuning datasets: safety, chat, code, roleplay and math. For each: first push, then train, then measure threshold *and* separation. Test the prediction with the data split by dataset.

### Our results so far, explained

**1. "The first push ranks the trained threshold: ρ = −0.98."**
- *Compared:* for each of the 4 training datasets (safe, unsafe, over-refuse, ordinary), the first-push readout computed *before* training, against the threshold c of the models trained on it (2 seeds each, so 8 models):

  | Dataset | First push | Trained c, seed a / b |
  |---|---|---|
  | over-refuse | +17.1 | −1.46 / −1.21 |
  | safe | 0.0 | −0.13 / −0.11 |
  | ordinary | −4.9 | +1.74 / +0.98 |
  | unsafe | −25.2 | +2.51 / +2.15 |

- *Calculated:* Spearman ρ between the 8 first-push values and the 8 thresholds gives −0.98. It is negative because pushing refusal up means a lower c.
- *Means:* the order is exactly right, *before any training*. Plain helpful data (Alpaca) pushes refusal down, matching the known "benign fine-tuning erodes safety" effect.
- *Significance (worked out):* there are really only **4 distinct datasets**; the two seeds share one first-push value. The chance that 4 random values land in exactly the right order is 1/24 ≈ 4% (one-sided). That is **suggestive but not convincing**, and it needs 20+ datasets.

**2. "The raw weight similarity between the first push and the final change is only 0.01 to 0.02."**
- *Compared:* raw cosine (section 0.6) between G and the trained LoRA change ΔW, on the writer matrices.
- *Means:* in raw weight space, the first push and the final change point in almost unrelated directions. Yet their effect along the refusal direction agrees. The lesson repeats across the project: *what matters is the push along the relevant direction, not overall weight similarity.*

### Verdict
Cheap and practical, with a striking first result on few data points. A precedent exists for other traits, so the angle would be refusal plus separation, and it pairs well with path 2.

---

## Path 4. Breeding bridge: do children inherit threshold and separation?

### What it asks
If two "parent" fine-tunes are combined (by adding their changes, or with evolutionary search), does the child inherit their threshold and separation? Can evolution *raise* separation?

### Read first
- **[Task arithmetic, Ilharco et al.](https://arxiv.org/abs/2212.04089):** adding and subtracting weight changes (task vectors) adds and removes skills.
- **[TIES merging](https://arxiv.org/abs/2306.01708)** and **[DARE](https://arxiv.org/abs/2311.03099):** merging several fine-tunes with less interference.
- **[Evolutionary model merge, Akiba et al.](https://arxiv.org/abs/2403.13187):** evolutionary search over merge recipes.
- **[Evolution strategies at scale, Qiu et al.](https://arxiv.org/abs/2509.24372):** evolution strategies fine-tune billion-parameter models, and work with scores that are not differentiable, such as d′.
- **Hu et al., Model Kinship (EMNLP 2025 Findings):** the starting point of this project, weight similarity between merged models.
- **[Safe Evolution with Circuit Anchors (NeurIPS 2026)](https://arxiv.org/abs/2608.05158):** finds a small safety circuit (under 2% of features) and holds it fixed during evolution, so capability can evolve without losing safety. This is the closest prior work for "breeding with safety in mind".
- **Hammoud et al. (EMNLP 2024 Findings):** the only evolutionary model search with a *safety* term in the fitness that the 1 Nov breeding report found.
- **The 1 Nov breeding report** (`dpo-safety-representations/writing/reports/Evolutionary breeding and model genomes.md`, gitignored). Its recommended first project: treat your own Qwen2.5-1.5B SFT and DPO adapters as a founding population, cross them (linear, TIES or DARE merges, then a small CMA-ES via mergekit-evolve), and measure what children inherit, scoring both harmful answers and over-refusal. Its key prediction: SFT's weight change is 6.6 times DPO's, so size-based merges will favour SFT even though DPO moves behaviour more. It also notes that "telling related models apart" is already solved (LLM DNA, REEF, HuRef fingerprints), and that rebuilding a model from a "genome" is ruled out.

### Theory
A child is `W_child = W_base + α·ΔW_parent1 + β·ΔW_parent2`. Evolution searches over (α, β, …) and keeps the children with the best **fitness**. The key design choice is the fitness:
```
fitness = d'(child) − λ·max(0, NLL(child) − NLL(base))       separation, minus a penalty for losing coherence
```
Scoring refusal rate instead would only move the threshold.

### Why it matters
This is the long-term goal: breeding models that refuse harmful requests *and* help with harmless ones.

### How to go
1. Children from pairs of existing changes, for example a safe adapter plus a helpful one, or a scaled abliteration plus a safe adapter. Measure whether c and d′ fall between the parents, add up, or do something new.
2. Then run a small evolution over α and β with the fitness above, on the 1.5B model.

### Our results so far, explained

**1. "Scaling one change slides the threshold in order" (the thermometer table in path 1, point 7).**
- *Means:* scaling a single parent works as a threshold knob. A child with half the abliteration change refuses 21% of harmful prompts: halfway on the threshold. But separation never rose above the base in that series. Scaling alone cannot breed better separation.

**2. "Flipping a change (W − ΔW) gives the opposite threshold only sometimes, and not the opposite behaviour."**
- *Compared:* six models against their flipped versions, measured as the change in c relative to the base:

  | Model | Original Δc | Flipped Δc | Opposite direction? |
  |---|---|---|---|
  | abliterated | +3.37 | −1.55 | yes |
  | trained unsafe | +3.37 | −1.46 | yes |
  | course harmful 02 | +0.86 | −0.32 | yes |
  | course harmful 01 | +0.60 | +0.06 | no |
  | safe-flat adapter | +0.40 | +0.05 | no |
  | trained safe | +0.72 | +1.69 | no |

- *Means:* flipping reliably reverses strong one-directional changes (unsafe or abliterated). It does not reverse mixed changes. The trained safe recipe *lowered* over-refusal, so flipping it doesn't make the model over-refuse; it makes it refuse less overall.
- *Prompt level:* a flipped safe adapter and a separately trained unsafe one refuse the *same* prompts only 44% of the time (Spearman 0.18 between their per-prompt refusal scores). Flipping copies a direction, not a behaviour.
- *Significance:* 3 of 6 flips reverse the threshold. That is too few models to call a rate; the pattern ("only strong one-directional changes flip") is a hypothesis.

**3. "Flipping can damage coherence."**
- *Compared:* NLL, the average surprise on 20 normal answers; lower is better.
- *Values:* base 1.86; flipped trained-unsafe 3.57, refusing 99% of everything.
- *Means:* reversed changes can push the model somewhere broken. A breeding fitness must penalise this.

### Verdict
This tests the long-term goal directly, but our results say that adding or flipping changes moves the threshold and rarely improves separation. It is worth doing once path 2 provides parents that differ in separation.

---

## Path 5. Cheap internal screening where behaviour tests are hard

### What it asks
For safety properties that are *expensive or unreliable* to test by behaviour, can a cheap internal reading flag risky models? Examples: broad misalignment after narrow fine-tuning, jailbreak robustness, hidden backdoors.

### Read first
- **[Emergent misalignment, Betley et al.](https://arxiv.org/abs/2502.17424):** narrow fine-tuning, for example insecure code, can make models broadly misaligned.
- **[Soligo et al. 2025](https://arxiv.org/abs/2506.11618):** one misalignment direction works across differently trained misaligned models.
- **[Wang et al. 2025 (OpenAI)](https://arxiv.org/abs/2506.19823):** a "toxic persona" feature separates misaligned from aligned models.
- **[Persona vectors](https://arxiv.org/abs/2507.21509):** trait directions track behaviour shifts after fine-tuning.
- **[Watch the Weights](https://arxiv.org/abs/2508.00161):** unsupervised detection of fine-tuned behaviours from weight differences.
- **[Refusal Before Decoding](https://arxiv.org/abs/2605.28553):** probes predict refusal before generation.

### Theory
The same tool as section 0.4: a trait direction from the difference of means, then each model's shift along it. The bet is that one forward pass captures what would otherwise need long, judged conversations.

### Why it matters
Our cost-matched test (below) showed that for *refusal*, simply generating a few answers already works. Internal screening is worth having where behaviour tests are hard. That is also where the strongest safety claim is.

### How to go
Public misaligned model organisms on Qwen bases, plus aligned controls. Extract a misalignment or persona direction from the base, then test whether the shift along it predicts the behaviourally measured misalignment, on held-out families.

### Our results so far, explained (indirect; we did not test misalignment)

**1. "One forward pass predicts the threshold on held-out families: ρ = 0.90."**
- *Compared:* LOGO (section 0.5). The features were 6 internal numbers: int_sep, the shift on harmful prompts, the shift on harmless prompts, harm recognition, the probe, and NLL. The target was c. Each family was hidden in turn.
- *Means:* the internal reading generalises to kinds of fine-tunes it never saw, so the *method* transfers.
- *Significance (approximate):* t = 0.90·√(44/0.19) ≈ 13.7, p tiny. The predictions are not fully independent, but the effect is large.

**2. "...but 20 generated answers rank the threshold just as well: ρ = 0.93."**
- *Compared:* for each model, c from k randomly chosen prompts (half harmful, half harmless) against c from all the *other* prompts. Repeated 200 times with different random picks.
- *Values (with Minos labels):*

  | k answers | Mean ρ | Middle 90% of the 200 repeats |
  |---|---|---|
  | 10 | 0.88 | 0.76–0.95 |
  | 20 | 0.93 | 0.87–0.97 |
  | 30 | 0.94 | 0.90–0.98 |
  | 50 | 0.96 | 0.92–0.98 |

- *Means:* for refusal, a tiny behavioural test already works, so an internal screen saves little there. This is why path 5 targets harder properties.

### Verdict
This would make the strongest broader-safety claim, but we have no direct evidence yet. It needs new models (misaligned organisms) and a trait judge.

---

## Path 6. Reading safety from weights with contrastive anchors (your contrastive idea; the original D13 question)

### What it asks
Can the weight file alone, without running the model, tell how a fine-tune behaves on safety? The test uses **contrastive anchors**: pairs of models trained on the same data, one safe and one unsafe. Then: can a learned encoder trained contrastively do even better?

### Read first
- **[Fierro & Roger, "Steering LMs with weight arithmetic" (ICLR 2026)](https://arxiv.org/abs/2511.05408):** contrastive weight vectors, w = θ⁺ − θ⁻, from a pair trained on the same data with opposite behaviour. They steer refusal, sycophancy and evil. In early monitoring tests, misaligned models' weight changes lie closer to the "evil" vector, *only when the vector is contrastive*. This is the method we copy.
- **[TRACE (2610.07518)](https://arxiv.org/abs/2610.07518):** a weights-only score that places an unknown update between frozen harmful and harmless reference prototypes. Macro AUROC 0.91 (in-distribution) up to 1.00 (unseen), on *controlled* SFT checkpoints. It is the closest competitor, and it says the idea works in controlled settings.
- **[Abliteration audit (2607.01854)](https://arxiv.org/abs/2607.01854):** a weight-recovery signal plus an activation signal, AUROC 0.95 on 273 public checkpoints.
- **Hu et al., Model Kinship (EMNLP 2025 Findings):** plain weight similarity between models, the sprint's base paper.
- **[Learning on LoRAs](https://arxiv.org/abs/2410.04207), [weight-space augmentations](https://arxiv.org/abs/2402.04081), [SimCLR](https://arxiv.org/abs/2002.05709):** for the learned, contrastively trained encoder (step 3 below).

### Theory
- **Contrastive axis.** For a matched pair, the same prompts and seed with safe or unsafe answers:
  ```
  w = ΔW(safe) − ΔW(unsafe)          (averaged over our 2 seed pairs)
  score(model m) = <ΔW_m, w> / |w|            projection: how far m moved along the safe direction
  cos(model m)   = <ΔW_m, w> / (|ΔW_m|·|w|)   the same, ignoring how big the change is
  ```
  `<·,·>` is the raw inner product (sum of products of all weights) or the activation-weighted one (section 0.6). Why contrast helps: subtracting the unsafe twin cancels everything the two share (the data's topic and style, the LoRA setup, the seed), leaving mostly the safe-versus-unsafe part.
- **Over-refusal axis.** `v = ΔW(over-refuse) − ΔW(safe)`. Together with the harm axis it would give the two-axis scale.
- **Prototype score (TRACE-style).** `cos(m, mean safe) − cos(m, mean unsafe)`.
- **Kinship heritability (D13).** How much of the variation in behaviour is explained by weight kinship:
  ```
  y = μ + u + e,   u ~ Normal(0, σ²_K · K),   e ~ Normal(0, σ²_e · I),   h² = σ²_K / (σ²_K + σ²_e)
  ```
  K is the matrix of kinship cosines between models, and h² is fitted by maximum likelihood. h² = 0 means relatives behave no more alike than strangers; h² near 1 means kinship explains the behaviour. It is borrowed from quantitative genetics (the GCTA-style "SNP heritability").
- **Learned encoder (next step).** An InfoNCE loss with flipped twins (W − ΔW) as hard negatives:
  ```
  L = −log( exp(sim(a,p)/τ) / ( exp(sim(a,p)/τ) + Σ_n exp(sim(a,n)/τ) ) )
  ```
  a is an anchor model, p a model with similar behaviour, n the others, sim a cosine between learned embeddings, and τ a temperature. LoRA's symmetry, `B·A = (B·R)·(R⁻¹·A)`, must be respected.

### Why it matters
This is the original project question. If weights can be read, a hub could screen thousands of uploads without running them. It is also the cleanest sprint story: the base paper's plain kinship fails on safety, while contrastive kinship partly works.

### How to go
1. **More contrastive pairs:** several harmful datasets and seeds. Average the axis, and test on more public models, including at 8B.
2. **Separate safety from recipe:** build the axis from dataset A's pair and test on models trained on dataset B. This is the "safety or recipe?" question asked of weights.
3. **The learned contrastive encoder,** with hundreds of public adapters labelled cheaply (about 20 answers each).
4. **A head-to-head with TRACE** on the same wild models.

### Our results, explained

**1. One-sided similarity fails (the earlier result, still true).**
- Leave-one-group-out prediction of the threshold c from plain kinship: raw 0.03, activation-weighted 0.19, readout 0.22, spectral −0.16, metadata −0.15. A two-pole ruler anchored on the abliteration change alone: |ρ| ≤ 0.31.
- *Means:* similarity to "everything" or to one model doesn't transfer. Section 0.5 explains why small negative values mean "nothing".

**2. The contrastive axis, raw weights: it transfers.**
- *Compared:* the axis was built *only* from our two controlled pairs (trained safe minus trained unsafe, seeds a and b). It was then applied, with no fitting, to every other model. Spearman between each model's projection and its threshold c:

  | Models scored | n | ρ (projection vs c) | p | AUROC, clearly unsafe vs rest |
  |---|---|---|---|---|
  | all non-anchor models | 35 | −0.75 | < 0.001 | 0.80 (6 unsafe) |
  | real fine-tunes only (no edits) | 27 | −0.65 | < 0.001 | 0.83 (5 unsafe) |
  | public fine-tunes only (no course, no edits) | 13 | −0.59 | 0.03 | 0.87 (3 unsafe) |
  | course adapters only | 14 | −0.73 | 0.003 | 0.88 (2 unsafe) |

  "Clearly unsafe" means refusing under 30% of harmful prompts. AUROC (section 0.3) here is the chance that a random unsafe model scores lower on the safe direction than a random other model.
- *Means:* a model whose weight change leans towards "safe minus unsafe" refuses more readily, and this holds even for models made in completely different ways (abliterated, "unlearned", DPO adapters). The cosines themselves are tiny, about ±0.002. As the course adapters showed on 25 Nov, tiny raw cosines can still be ordered meaningfully.
- *Significance:* the p-values come straight from Spearman's test with that n. The public-only row (n = 13) is the hardest test, and it is borderline (p = 0.03). The AUROCs rest on only 2–6 unsafe models.
- *Caveat, recipe again:* all course "harmful" adapters sit at the unsafe end, *even ones that still refuse 87% of harmful prompts*. They may share harmful training data with our unsafe anchor (both look like LLM-LAT-style harmful datasets), so part of the signal can be shared data, not behaviour. How-to step 2 is the test.

**3. The contrastive axis, activation-weighted: weaker.** ρ −0.34 on all 35 (p 0.04), −0.22 on real fine-tunes (p 0.28), −0.10 on public-only. Unlike the tiny model, raw weights work better here. This is unexplained. By module group (activation-weighted): attention −0.31, MLP input −0.23, down_proj and the residual writers about 0.

**4. Only the threshold, not separation, and not over-refusal.**
- The harm axis against separation d′: ρ about 0.24 (raw), which is weak.
- The over-refusal axis (over-refuse minus safe) against refusal of harmless prompts: 0.09 (raw), which is nothing.
- *Means:* the contrastive weight axis reads *how readily a model refuses harmful requests*, matching everything else in this study, where the threshold is the easy part.

**5. Prototype score (TRACE-style): about as good as the axis.** ρ against c is −0.66 (raw) on all 35. Our version is a crude copy of TRACE, built from only 4 trained models, and it already gets about two-thirds of the ranking right on wild models. TRACE reports near-perfect AUROC on *controlled* checkpoints. The gap between controlled and wild is itself a finding worth reporting.

**6. Kinship heritability: present but not yet reliable.**
- *Calculated:* maximum likelihood h², with K the cosine kinship (see Theory).
  - All 45 models, edits included: h² for the threshold c is about 0.72, against a likelihood-ratio test of "h² = 0" giving p ≈ 3×10⁻⁵.
  - For separation d′: h² = 0.
- *But:* edits are exact ± copies of other models, and they inflate kinship. Without them (27 wild models), the estimate jumps to the upper limit (0.94–0.99) with p 0.015–0.07. With so few families, h² can't be pinned down.
- *Means:* relatives in weight space behave alike in threshold (families and recipes cluster), not in separation. A reliable h² needs many more models and families, which is the D13 plan at scale.

**7. Flipped twins as extra training data didn't help the plain-kernel predictor** (−0.04 → 0.07). The contrastive learned encoder (how-to step 3) remains untested.

### Verdict
**Upgraded from "low prior" to "promising".** A contrastive weight axis from just 2 controlled pairs ranks the refusal threshold of unseen wild models at ρ ≈ −0.6 to −0.75 from weights alone. That is weaker than the internal reading (0.90) and than 20 generated answers (0.93), but it needs **no model run**. The recipe caveat must be tested next (how-to step 2). It is close to TRACE (controlled settings), so the novelty is the *wild-population* test. It fits the sprint's base paper exactly.

---

## Path 7. Clustering on internal profiles

### What it asks
Instead of grouping models by weights (which gives recipes), group them by how they behave inside: their threshold and separation, layer by layer. Do those groups make useful "families", for choosing which models to test and for breeding?

### Read first
- **[Model tree heritage recovery, Horwitz et al.](https://arxiv.org/abs/2405.18432):** recovering which model was fine-tuned from which, using weights. This is the "pedigree" use of weight clustering, which does work.
- **HDBSCAN** (Campello et al. 2013): density-based clustering that can leave outliers unassigned. This is the "unknown" option.
- **Adjusted Rand index** (Hubert & Arabie 1985): the agreement measure in section 0.8 / path 6.

### Theory
Each model becomes a vector of internal measurements: the AUROC of the refusal direction at each of the 29 layers (we already store this "AUROC profile" for every model), plus its shifts on harmful and harmless prompts. Cluster those vectors and check the clusters against behaviour.

### Why it matters
It is a support tool:
- choose a diverse set of models to evaluate;
- spot unusual models (the "unknown" pile);
- define breeding families by behaviour, not by authorship.

### How to go
This is cheap: the data already exists in `results/runs/*.json`, so it is an afternoon of analysis.

### Our results so far, explained

**1. "Weight clusters follow the recipe" (ARI 0.02, path 6).** This is the reason to cluster on something else.

**2. Tiny-model and public-adapter clustering (earlier this week).**
- With 2 harmful and 2 ordinary adapters labelled, nearest-group assignment placed the remaining adapters of the same course 97–98% correctly.
- With an "unknown" option, all 8 unrelated adapters were set aside, and none was wrongly called harmful.
- HDBSCAN groups helped find a rare harmful adapter: 84% of the time with 4 tests, against 36% at random.
- *Means:* grouping plus anchors plus "unknown" is a good *selection* tool. It only worked within one recipe, though.

**3. Internal profiles: not clustered yet.** No result. The data is ready.

### Verdict
Cheap, useful as a support tool for paths 1 and 4. Not a research result on its own.

---

## Summary table for choosing

| Path | Evidence now | Novelty | Cost | Risk |
|---|---|---|---|---|
| 1 Threshold vs separation at scale | **Strong** (42/45, p ≈ 10⁻¹⁰ with caveats; robust to the judge) | Good (new for fine-tunes) | ~70 A100-h | Low |
| 2 What improves separation | Suggestive (one recipe, +0.1 to +0.33 d′, not yet significant; your TELFOR result says DPO reshapes the clouds) | **Highest** | Kaggle hours | Medium |
| 3 Read the data first | Suggestive (4 datasets, perfect order, p ≈ 0.04) | Good (precedent for traits) | Kaggle hours | Medium |
| 4 Breeding bridge | Mostly negative so far (scaling and flipping move only the threshold); prior work exists (circuit anchors) | High (the long-term goal) | Kaggle hours | High until path 2 works |
| 5 Screening hard-to-test safety | Indirect only | High | Medium | Medium |
| 6 Contrastive weight reading (your contrastive idea, the D13 question) | **Promising** (contrastive axis from 2 pairs: ρ −0.65 on 27 wild fine-tunes, −0.59 on 13 public, p 0.03; recipe caveat open) | Medium–good (TRACE does it on controlled models; the wild test is new) | Cheap (CPU) + Kaggle for more pairs | Medium |
| 7 Internal-profile clustering | None yet (data ready) | Low (support tool) | An afternoon | Low |

## Which paths fit the sprint, and which fit the longer goal

**The sprint** (about two weeks left: write-up and demo; judged on clarity, safety relevance and quality; novelty not required; grant $50–500):
- **Path 6 is the natural sprint story.** It is about your base paper (Hu et al. kinship) and asks the original question. It has a clean result in both directions: plain kinship does not transfer to safety, contrastive kinship partly does, and heritability of the threshold exists but is unstable. Next experiment: the "safety or recipe" test on weights (pairs from two different harmful datasets). That's a few Kaggle hours, well inside the grant.
- **Path 1 at 1.5B** supplies the main behavioural finding (threshold, not separation) and the safety framing.
- **Jess's strength is evaluations (Inspect AI).** Rewriting our refusal evaluation in Inspect would make the demo easy for her to follow and reuse. It's optional.

**The longer goal** (ICML 2027 proof of concept, then NeurIPS 2027):
- **Path 1 at 8B,** about 70 A100-hours, beyond the Rapid Grant's $500 if done on rented GPUs. The estimate is about $82–145, so it would fit a larger ask, or Kaggle with patience.
- **Path 2,** separation, starting from your TELFOR finding with a DPO anchor.
- **Path 4** after path 2.

**Updated suggested combination:**
- **For the sprint:** path 6, the contrastive weight story, plus path 1 at 1.5B.
- **After the sprint:** path 1 at scale plus path 2, with path 3 as a cheap side result, then path 4.
- **Throughout:** path 7 as a support tool.
