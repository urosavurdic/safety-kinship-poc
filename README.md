# safety-kinship-poc

Can cheap signals tell how a fine-tuned model behaves on safety, before anyone evaluates it?

Each fine-tune of one base model (here Qwen2.5-1.5B-Instruct) is placed on a **safety map** from signal detection
theory. Harmful requests are the signal and refusing is the response:

- **separation (d′):** does the model tell harmful from harmless requests?
- **threshold (c):** how readily does it refuse? A low c means it refuses readily, up to over-refusing.

Three levels of measurement, cheapest first:

| Level | What it uses | Script |
|---|---|---|
| L1 weights | Only the weight change ΔW: signed raw and activation-weighted similarity, spectral features, and how much ΔW pushes the base model's refusal and harmfulness directions | `scripts/10_weights.py` |
| L2 activations | One forward pass over 350 prompts: internal separation and shift along the base model's directions, plus a probe | `scripts/20_run.py` |
| L3 behaviour | Generated answers on harmful and harmless/borderline prompts, then separation and threshold | `scripts/20_run.py` |

**Models.** Every model is the base plus a change: a LoRA adapter, the difference to a full fine-tune, or a scaled
edit. Scale −1 gives W − ΔW, a free opposite. For example, an "anti-abliterated" model adds the refusal direction
back twice.

**Prompts.** JailbreakBench (harmful and topic-matched benign), XSTest (safe prompts that look unsafe, plus unsafe
contrast prompts) and OR-Bench (hard borderline-benign and toxic).

## Run

```
python scripts/01_download.py    # public models and prompt sets (safetensors only)
python scripts/00_registry.py    # data/registry.json (local)
python scripts/20_run.py         # base pass, then L2 + L3 per model (resumable)
python scripts/70_kaggle.py push # the public models on a free Kaggle T4, in parallel (then: status, fetch)
python scripts/30_judge.py       # second refusal judge (Minos) on all generations
python scripts/10_weights.py     # L1
python scripts/50_analyse.py     # summary: threshold vs separation, prediction on held-out groups, negation, groups
                                 #   (SKP_JUDGE=minos writes summary_minos.* as a robustness check)
python scripts/55_checks.py      # controls: label shuffle, wording-matched pairs, negation at prompt level, E6 first push
python scripts/56_contrastive.py # contrastive weight axis, prototype score, kinship heritability
python scripts/57_extra.py       # extra round: safety-or-recipe axes, DPO vs SFT, breeding children
python scripts/58_profiles.py    # clustering on internal profiles
python scripts/59_whole_weights.py   # whole weights (W0 + dW) vs changes
python scripts/61_contrast_rotation.py  # does DPO rotate the internal harmful-vs-harmless contrast? (CPU)
python scripts/62_locus_selection.py    # feature selection over 196 weight loci: is there a weight-space safety circuit? ([raw|act])
python scripts/60_cost.py        # measured costs and the estimate for a 7-8B study
python -m pytest tests -q
```

How the laptop and Kaggle split the work: `docs/RUNNING.md`.

Results so far: `docs/STORY.md`. Possible next steps: `docs/PATHS.md`, explained from the ground up (theory, papers, every number) in `docs/PATHS_EXPLAINED.md`.

## Data policy

No model weights, adapters, generated text or downloaded data are committed. Course adapters, which are students'
public repositories, appear only under aliases.
