# Research paths from here (options to choose from; not decided)

Each path: the question, the evidence so far, a first experiment, rough cost, and what result would change the plan.

| # | Path | Evidence so far | First experiment | Cost | Value / risk |
|---|---|---|---|---|---|
| 1 | **Threshold vs separation at scale** (main paper candidate) | 42/45 models at 1.5B, robust to the judge | 7–8B (Llama-3.1-8B-Instruct, Qwen2.5-7B-Instruct), 150+ public fine-tunes, 128-token answers, validated judge, jailbreak prompts | ~70 A100-h (see `results/cost_sheet.md`) | High value; low risk that it vanishes, moderate novelty (the same analysis exists for system prompts, not fine-tunes) |
| 2 | **What improves separation?** (the "two clouds") | Only the selective "safe" recipe raised d′ (+0.1 to +0.3); internal separation unchanged. First DPO pair: DPO-safe rotates the internal contrast far more than SFT (cosine 0.34 vs 0.51–0.75), as TELFOR found, but over-trained into refusing everything; a gentler DPO is needed for the behavioural test | Compare, measuring Δd′, Δc and internal separation: selective SFT; conditional steering (CAST); false-refusal-direction ablation; a "push apart" LoRA (RepBend / contrastive); reasoning before answering | Kaggle hours at 1.5B | Highest novelty; defines what breeding should optimise (separation, not refusal rate) |
| 3 | **Read the data first** (dataset screening) | First push predicts the trained threshold: ρ −0.94 over 6 datasets from 2 sources (p ≈ 0.005) | 20–30 public fine-tuning datasets: first push → train → measure; also predict separation, not just threshold. Compare with persona-vector data screening (arXiv 2507.21509) | Kaggle, ~1 h per 8 datasets | Cheap and practical; precedent exists for other traits, so position it as refusal + separation |
| 4 | **Breeding bridge** | 7 merged children: threshold inherited roughly additively (ρ 0.93) and predictable from weights (readout ρ −0.75); separation never bred up; one strong (DPO) parent dominates | Children = sums of parent changes: do they inherit threshold and separation? Then a small evolution over mixing weights, scored on separation + coherence | Kaggle hours | Directly tests the long-term goal; depends on path 2 for parents that differ in separation |
| 5 | **Cheap internal screening where behaviour tests are hard** | Refusal is cheap to test, so screening adds little there | Misalignment (public model organisms), jailbreak robustness, hidden behaviours: does a persona-vector-style reading predict them? | Medium | This is where internal screening is worth having; strongest broader-safety link |
| 6 | **Contrastive weight reading** (your contrastive idea; the D13 question) | One-sided similarity fails. A contrastive axis (safe − unsafe pair) ranks unseen models' threshold: within the course family at ρ −0.70 to −0.79 for axes from 2 datasets and 2 methods (safety, not just data); on public models only via the 4 full fine-tunes; public LoRAs not yet (n = 9). Heritability of threshold present but unstable | Done: second dataset and DPO pairs. Next: 3–5 datasets pooled, 20–30 more public LoRAs, then a learned contrastive encoder; head-to-head with TRACE | Cheap (CPU) + Kaggle | Promising; best fit for the sprint (base paper = Hu kinship) |
| 7 | **Clustering on internal profiles** | Done: profile clusters follow behaviour (ARI 0.31) more than weights (0.02) or family (0.03), but only by isolating extremes | Only as an outlier flag when choosing models to test | Done | Support tool only |

## Dropped or parked

- **Dropped:** *one-sided* weight similarity (plain kinship to all models, or to a single anchor) as a safety predictor; spectral U/V/Σ features (sign-blind); DCT and depth profiles. *Contrastive* similarity is kept (path 6).
- **Selecting a small weight-space "circuit" of loci (per-layer, per-matrix feature selection):** tested on 30 Nov; the signal is spread over nearly all loci (polygenic), and the plain sum beats every selection.
- **Comparing whole weights (W0 + ΔW) instead of changes:** checked on 30 Nov; not a separate signal (alone it measures change size; with two poles it equals the contrastive axis).
- **Kinship heritability:** computed on 30 Nov. It is present for the threshold, but its estimate is unstable with only 27 wild models; it needs more families (path 6 at scale).

## Suggested combination (updated: see `docs/PATHS_EXPLAINED.md`, last section)

For the sprint: path 6 plus path 1 at 1.5B, with paths 3 and 4 as side results. After the sprint: path 1 at scale plus path 2 (with a gentler DPO), path 3 at 20+ datasets, then path 4.

### Earlier suggestion

Path 1 as the main line, plus path 2 at 1.5B, which is the novelty and feeds breeding. Path 3 is a cheap side result. Path 4 comes after
path 2 gives parents with different separation. Path 5 only if the project wants a broader safety claim.

## What would change the plan

- **Path 1 fails at 8B:** the finding is model-specific. Paths 2 and 3 at 1.5B become the paper.
- **Path 2 finds a method that clearly raises separation:** it becomes the centre, and breeding gets a concrete score.
- **Path 3 holds on 20+ datasets:** "screen the data, not the model" becomes a practical contribution.
- **Path 6 works:** weights-only screening comes back.
