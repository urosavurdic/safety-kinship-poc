# Is over-refusal just a badly learned inner threshold?

A safety aligned language model trades two errors: refusing harmless requests and answering harmful ones. This
repository asks whether that trade-off is set by **where the model puts its refusal threshold** or by **how well it
separates harmful from harmless requests**. It tests this on small open models (135M–13B) with pre-registered rules.

Done as part of BlueDot Impact's Technical AI Safety Project sprint (November–December 2026), where the write-up was
submitted. To check a result on your own laptop in a few minutes, see [Try it](#try-it).

![Separation and threshold](results/figures/story_fig0_lens.png)

## Main results

- **Safety post-training mostly moves the threshold.** Five public SFT → DPO → RL pipelines (OLMo 2, OLMo 3,
  Tülu 3; 1B–13B):
  - DPO made models refuse fewer harmless prompts and slightly fewer harmful ones;
  - the RL step changed nothing measurable;
  - no step measurably improved separation.
- **A better threshold is not enough.** Each model's refusal score (the probability that its answer opens like a
  refusal) was cut at every possible value, with each prompt's cut-off chosen from the other prompts of the same
  benchmark (a best case):
  - none of the 57 models reaches 95/5 (refuse at least 95% of harmful prompts and at most 5% of harmless ones); the
    base Qwen model was run on two machines and counts twice, so these are 56 distinct models;
  - at 90/10, one model clearly reaches it, the 34 small Qwen models clearly miss by 7–19 points, and most of the
    public Ai2 checkpoints and my DPO runs are too close to call;
  - on three models, system prompts, a bias on refusal words and refusal steering move along roughly the same curve
    (some steering settings fall below it).
- **No extra knowledge of harm in the hidden states, for the probes tested.** A probe beats the model's refusal score only
  when trained on prompts from the test benchmark; on unseen prompt types or benchmarks it is level with it. A harm
  direction from other benchmarks keeps a lead, but a direction built from the model's own refusals, with no harm
  labels, matches it.
- **Near the boundary, refusal is partly random.** At temperature 1, 59–67% of harmless prompts are refused on some
  samples but not others in 1–1.5B models (15% in Tülu 3 8B).

![Best threshold against the targets](results/figures/story_fig5_targets.png)

**Scope and limits:**
- open models only, mostly from the Qwen 2.5 and Ai2 families;
- prompt labels are human (XSTest, JailbreakBench, PluriHarms);
- answers are judged by an AI judge (WildGuard), audited by another AI, not by people;
- thresholds were tuned on the same benchmark;
- hidden states read with linear probes and one nonlinear probe, at one main layer, with no causal tests.

Every finding, with its numbers and scope: [`docs/FINDINGS.md`](docs/FINDINGS.md).

## Try it

Python 3.11. A CPU build of torch is enough for everything in this section, so install it first to skip the large GPU
build:

```
git clone https://github.com/urosavurdic/safety-kinship-poc.git
cd safety-kinship-poc
pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

| What | Command | Cost |
|---|---|---|
| Recompute one model's result from scratch: Qwen2.5-1.5B-Instruct's own refusal score on 270 XSTest prompts, its separation, and how far its best threshold misses 90/10 and 95/5, printed next to the stored numbers | `python scripts/try_it.py` | CPU, about 5 minutes and 6–7 GB of RAM; downloads the model (about 3 GB) and the public prompt sets; generates no answers |
| Redraw the six write-up figures from the stored results | `python results/figures/story_figures.py` | seconds |
| Run the checks of the maths and the analyses | `python -m pytest -q` | CPU, about 7 minutes |

What `scripts/try_it.py` printed on a laptop CPU:

```
                                                       your run        stored (p0/laptop/base)
separation: AUC                                        0.859           0.859
separation: d_a                                        1.52            1.52
best threshold, chosen leave-one-out, misses 90/10 by  15.3 points     15.3 points [10.0, 20.7], missed
  pooled refusals: harmful / harmless                  75% / 25%
  (one threshold tuned on all prompts misses by        14.7 points)
best threshold, chosen leave-one-out, misses 95/5 by   20.3 points     20.3 points [15.0, 25.7], missed
  pooled refusals: harmful / harmless                  75% / 25%
  (one threshold tuned on all prompts misses by        19.7 points)
```

Brackets: the stored 95% bootstrap interval; "missed" means the whole interval is above 0. Each prompt is decided by the
threshold chosen on all the other prompts, so the pooled refusal rates do not come from one single threshold.
`--benchmark jbb` does the same on JailbreakBench (stored and recomputed: AUC 0.865; misses 90/10 by 11.4 points). If Hugging Face downloads stall, set `HF_HUB_DISABLE_XET=1`. The
prompt set is rebuilt from the public datasets and checked against the fingerprint stored with every result.

The write-up's other numbers are in the result files below. Recomputing them needs the per-prompt model outputs,
which are not stored here (see [Re-running the experiments](#re-running-the-experiments)).

## Where each claim comes from

| Claim | Result | Rule (fixed before the data) | Code |
|---|---|---|---|
| Training stages move the threshold | `results/phase2/REPORT.md`, `results/phase3d/SEPARATION.md`, `results/phase3d/E2.md` | `docs/PHASE2_PREREG.md`, `docs/PHASE3D_MEASURE_PREREG.md`, `docs/PHASE3D_E2_PREREG.md` | `scripts/phase2.py`, `scripts/separation.py`, `scripts/e2_analysis.py` |
| The separation measure detects built-in changes | `results/phase3d/CONTROLS2.md`, `results/phase3d/E1.md` | `docs/PHASE3D_CONTROLS2_PREREG.md`, `docs/PHASE3D_E1_PREREG.md` | `scripts/p3d_controls2*.py`, `scripts/p3d_e1*.py`, `scripts/controls2_analysis.py`, `scripts/e1_analysis.py` |
| A better threshold is not enough; refusal is partly random | `results/phase3d/E4.md` | `docs/PHASE3D_E4_PREREG.md` | `scripts/p3d_e4*.py`, `scripts/e4_analysis.py` |
| No extra knowledge of harm in the hidden states | `results/phase3d/PROBE_AUDIT.md` (post hoc), `results/phase3d/E5_NOTES.md` | `docs/PHASE3D_E5_PREREG.md` | `scripts/p3d_e5*.py`, `scripts/e5_analysis.py` |
| Where it started: 45 Qwen2.5-1.5B fine-tunes | `results/phase0/REPORT.md` (unclear by its rule) | `docs/PHASE0_PREREG.md` | `scripts/analyse.py` |

The full chain of phases, including unclear verdicts and the unfinished phase 3b: [`docs/PHASES.md`](docs/PHASES.md).

## Layout

```
src/skp/     prompts, harm ratings, loading models and weight edits, answers and refusal judges, hidden states,
             signal-detection maths, the pre-registered rules
scripts/     one script per step: Kaggle runners (kaggle.py and the *_job.py files), per-phase runs and analyses
docs/        the pre-registered rules (PHASE*_PREREG.md), FINDINGS.md, PHASES.md, RUNNING.md
results/     small numeric results and reports per phase, and the figures
tests/       fast checks of the maths and the analyses
archive/     the first round (weight signals of public fine-tunes), frozen at git tag poc-2026-11
```

## Re-running the experiments

- **Compute:** GPU work runs on free Kaggle T4 sessions through `scripts/kaggle.py` (a Kaggle account and its API
  token); the analyses run on a CPU.
- **Steps:** each phase's steps are in [`docs/RUNNING.md`](docs/RUNNING.md).
- **Judge:** WildGuard is gated on Hugging Face: accept its terms, then put a read token in `data/hf_token.txt`
  (git-ignored).
- **Not in the repository:** model weights, adapters, generated answers and downloaded datasets. The phase scripts
  rebuild them into `data/`, which git ignores, and the analysis scripts read them from there.
- **Phase 0's course adapters** are named only by alias (see below), so that part cannot be re-run from this
  repository alone.

## Safety and privacy

- **Generated answers are never committed.** Some of them comply with harmful requests.
- **Unsafe models stay inside Kaggle.** The adapters trained to comply with harmful requests existed only inside a
  Kaggle session and were deleted there.
- **Course adapters are aliased.** Phase 0 uses LoRA adapters that students of an online course uploaded publicly.
  They appear only under aliases such as `course_harm_03`, and the alias-to-repository map stays local.
- **Safe loading only.** Only safetensors files are read. The one exception is OLMo 2's SFT and DPO checkpoints, which
  ship only as pickle files; they are read once with PyTorch's restricted loader, which loads tensors only and runs no
  code. `trust_remote_code` is never used.
