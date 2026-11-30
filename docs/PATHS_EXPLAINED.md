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

## Path 6. Learned weight reader (your contrastive idea)

### What it asks
Simple weight similarity failed to predict safety. Can a *learned* model, trained on many fine-tunes' weights with contrastive pairs, read safety from weight files alone, without running the model?

### Read first
- **[Learning on LoRAs, Putterman et al.](https://arxiv.org/abs/2410.04207):** networks that take LoRA weights as input and predict properties of thousands of fine-tunes, while respecting LoRA's symmetry.
- **[Eilertsen et al. 2020](https://arxiv.org/abs/2002.05688):** training settings recovered from weights, on 16,000 networks.
- **[DSiRe](https://arxiv.org/abs/2406.19395):** dataset size recovered from LoRA singular values.
- **[Weight-space augmentations](https://arxiv.org/abs/2402.04081):** contrastive learning on network weights, including augmentations.
- **[SimCLR](https://arxiv.org/abs/2002.05709):** the standard contrastive learning recipe and its InfoNCE loss.

### Theory
- **LoRA symmetry.** `B·A = (B·R)·(R⁻¹·A)` for any invertible matrix R, so the same change has many weight representations. A good weight reader must give the same answer for all of them; Learning on LoRAs builds this in.
- **Contrastive (InfoNCE) loss.** For an anchor model a, a positive p (similar behaviour) and negatives n (different behaviour, including a's flipped twin W − ΔW):
  ```
  L = −log( exp(sim(a,p)/τ) / ( exp(sim(a,p)/τ) + Σ_n exp(sim(a,n)/τ) ) )
  ```
  sim is the cosine between the learned embeddings and τ is a "temperature". The loss is small when the anchor is much closer to its positive than to all negatives. The flipped twin is a perfect "hard negative": identical structure, opposite direction.
- **Labels are now cheap:** about 20 generated answers per model (path 5, point 2).

### Why it matters
If it works, it's the cheapest possible screen: read the file, never run the model. That is the original goal of the project.

### How to go
1. Label a few hundred public adapters of one base with 20-answer behaviour tests.
2. Train a weight encoder (Learning-on-LoRAs style) with flipped twins as negatives.
3. Test on held-out families.

### Our results so far, explained (all point against simple weight readers)

**1. "Weights alone score about 0 on held-out families."**
- *Compared:* LOGO prediction of c (section 0.5) from each weight feature family:

  | Weight feature | Held-out ρ for c |
  |---|---|
  | Raw cosine (Hu kinship) | 0.03 |
  | Activation-weighted cosine | 0.19 |
  | Readout | 0.22 |
  | Spectral U/V/Σ + size | −0.16 |
  | Metadata baseline | −0.15 |

- *Means:* none of them beats chance by much. Section 0.5 explains why small negative values mean "nothing", not "opposite".
- *Significance (approximate):* with n = 46, |ρ| must exceed about 0.29 for p < 0.05. Only the readout comes near that (0.22), so it is **not significant**.

**2. "Weight groups don't match behaviour groups: ARI 0.02."**
- *Compared:* groups found by HDBSCAN on activation-weighted weight similarity (12 groups, 6 models unassigned) against groups found by k-means on (c, d′).
- *Calculated:* the adjusted Rand index counts pairs of models put together or apart by both groupings, corrected for chance: 0 is random agreement, 1 is identical groupings.
- *Means:* models that look alike in weights do not behave alike. Weight similarity finds *recipes*.

**3. "Adding flipped twins as training examples didn't help."**
- *Compared:* the same kernel predictor, with and without the edited (flipped or scaled) models allowed in training, scored on non-edited models. For example, activation-weighted, c: −0.04 without and 0.07 with.
- *Means:* the free opposites can't rescue a feature that carries no signal. A *learned* encoder might extract one, but that is untested.

**4. Background from the tiny model.**
- With the same seed, the opposite training preference gave a near-perfect mirror (raw cosine −0.96 to −1.00).
- With a new seed, raw cosine fell to about 0.04, but activation-weighted cosine stayed at 0.93.
- *Means:* weights do carry the safety direction *within one recipe and seed family*. Across unrelated recipes they don't, at least not linearly.

### Verdict
Low chance of success, given everything above. But one well-designed test, with hundreds of cheaply labelled adapters, would settle whether weights can predict safety at all. A negative result there is publishable too.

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
| 2 What improves separation | Suggestive (one recipe, +0.1 to +0.33 d′, not yet significant) | **Highest** | Kaggle hours | Medium |
| 3 Read the data first | Suggestive (4 datasets, perfect order, p ≈ 0.04) | Good (precedent for traits) | Kaggle hours | Medium |
| 4 Breeding bridge | Mostly negative so far (scaling and flipping move only the threshold) | High (the long-term goal) | Kaggle hours | High until path 2 works |
| 5 Screening hard-to-test safety | Indirect only | High | Medium | Medium |
| 6 Learned weight reader | Negative for simple readers | Medium | Medium | High (low prior) |
| 7 Internal-profile clustering | None yet (data ready) | Low (support tool) | An afternoon | Low |

**Suggested combination:** path 1 as the main line. Path 2 for novelty, which also feeds path 4. Path 3 as a cheap side result. Path 7 as a tool along the way.
