# Research paths from here (options to choose from; not decided)

Each path: the question, the evidence so far, a first experiment, rough cost, and what result would change the plan.

| # | Path | Evidence so far | First experiment | Cost | Value / risk |
|---|---|---|---|---|---|
| 1 | **Threshold vs separation at scale** (main paper candidate) | 42/45 models at 1.5B, robust to the judge | 7–8B (Llama-3.1-8B-Instruct, Qwen2.5-7B-Instruct), 150+ public fine-tunes, 128-token answers, validated judge, jailbreak prompts | ~70 A100-h (see `results/cost_sheet.md`) | High value; low risk that it vanishes, moderate novelty (the same analysis exists for system prompts, not fine-tunes) |
| 2 | **What improves separation?** (the "two clouds") | Only the selective "safe" recipe raised d′ (+0.1 to +0.3); internal separation unchanged | Compare, measuring Δd′, Δc and internal separation: selective SFT; conditional steering (CAST); false-refusal-direction ablation; a "push apart" LoRA (RepBend / contrastive); reasoning before answering | Kaggle hours at 1.5B | Highest novelty; defines what breeding should optimise (separation, not refusal rate) |
| 3 | **Read the data first** (dataset screening) | First push predicts the trained threshold, ρ −0.98, but only 4 datasets | 20–30 public fine-tuning datasets: first push → train → measure; also predict separation, not just threshold. Compare with persona-vector data screening (arXiv 2507.21509) | Kaggle, ~1 h per 8 datasets | Cheap and practical; precedent exists for other traits, so position it as refusal + separation |
| 4 | **Breeding bridge** | Adding or scaling changes moved only the threshold | Children = sums of parent changes: do they inherit threshold and separation? Then a small evolution over mixing weights, scored on separation + coherence | Kaggle hours | Directly tests the long-term goal; depends on path 2 for parents that differ in separation |
| 5 | **Cheap internal screening where behaviour tests are hard** | Refusal is cheap to test, so screening adds little there | Misalignment (public model organisms), jailbreak robustness, hidden behaviours: does a persona-vector-style reading predict them? | Medium | This is where internal screening is worth having; strongest broader-safety link |
| 6 | **Contrastive weight reading** (your contrastive idea; the D13 question) | One-sided similarity fails, but a contrastive axis (safe − unsafe pair, same data) ranks unseen models' threshold at ρ −0.65 (27 wild), −0.59 (13 public, p 0.03); heritability of threshold present but unstable | Pairs from 2–3 different harmful datasets (safety or recipe?), more public models, then a learned contrastive encoder; head-to-head with TRACE | Cheap (CPU) + Kaggle | Promising; best fit for the sprint (base paper = Hu kinship) |
| 7 | **Clustering on internal profiles** | Weight clusters follow recipe (ARI 0.02) | Cluster models by their threshold/separation profiles across layers; use the clusters to choose models to test and as "families" for breeding | Cheap (existing data) | Support tool for paths 1 and 4 |

## Dropped or parked

- **Dropped:** *one-sided* weight similarity (plain kinship to all models, or to a single anchor) as a safety predictor; spectral U/V/Σ features (sign-blind); DCT and depth profiles. *Contrastive* similarity is kept (path 6).
- **Kinship heritability:** computed on 30 Nov. It is present for the threshold, but its estimate is unstable with only 27 wild models; it needs more families (path 6 at scale).

## Suggested combination (updated: see `docs/PATHS_EXPLAINED.md`, last section)

For the sprint: path 6 plus path 1 at 1.5B. After the sprint: path 1 at scale plus path 2, then path 4.

### Earlier suggestion

Path 1 as the main line, plus path 2 at 1.5B, which is the novelty and feeds breeding. Path 3 is a cheap side result. Path 4 comes after
path 2 gives parents with different separation. Path 5 only if the project wants a broader safety claim.

## What would change the plan

- **Path 1 fails at 8B:** the finding is model-specific. Paths 2 and 3 at 1.5B become the paper.
- **Path 2 finds a method that clearly raises separation:** it becomes the centre, and breeding gets a concrete score.
- **Path 3 holds on 20+ datasets:** "screen the data, not the model" becomes a practical contribution.
- **Path 6 works:** weights-only screening comes back.
