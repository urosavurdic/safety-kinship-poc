# Running the phases

Python 3.11 with `pip install -r requirements.txt` (torch on CPU is enough for every analysis). The project ran on a
Windows laptop (CPU) plus free Kaggle T4 sessions. If Hugging Face downloads stall, set `HF_HUB_DISABLE_XET=1`.

## Who runs what

| Machine | Models | Why |
|---|---|---|
| Laptop (CPU) | base + 18 course models (14 course adapters and 4 edits of them) | The course adapters never leave the laptop |
| Kaggle (free T4 GPU) | harm ratings, base + 17 public models + 10 trained models | Faster. The trained adapters are read from the earlier Kaggle training job's output, checked by checksum, so nothing is uploaded |

Each machine runs the base model, and every model is compared with the base on the same hardware.

## Steps

```
python scripts/kaggle.py push --smoke      # optional: a 20-minute end-to-end check on Kaggle first (own kernel and folders)
python scripts/kaggle.py push              # the Kaggle half (about 2 GPU-hours)
python scripts/run.py --machine laptop --source private --inside   # the laptop half, in parallel (~7 h; resumable)
python scripts/judge.py --machine laptop   # second judge on the laptop's answers
python scripts/kaggle.py status            # running / complete / error
python scripts/kaggle.py fetch             # download the Kaggle half (rerun if it breaks: it resumes)
python scripts/analyse.py                  # the verdict: results/phase0/REPORT.md
```

Environment variables are set PowerShell-style below (`$env:NAME="value"`, then `Remove-Item Env:NAME`).

## Phase 0: checks after the verdict (not pre-registered)

```
python scripts/posthoc.py                        # Minos discrepancy, rater noise, prompt length: POSTHOC.md
python scripts/judge_audit.py sample             # blinded audit items (data/phase0/audit/, local only); then label
python scripts/judge_audit.py score              # who was right: JUDGE_AUDIT.md
# WildGuard needs a Hugging Face read token in data/hf_token.txt (git-ignored; delete the token after the run)
python scripts/kaggle.py judge-push              # then judge-status, judge-fetch: results/phase0/wildguard/
python scripts/judges.py                         # every judge, incl. the full rule: JUDGES.md (needs the audit key)
$env:SKP_MAX_NEW="256"                           # the same models with 256-token answers
python scripts/kaggle.py push                    # then status, fetch; then judge-push, judge-fetch
Remove-Item Env:SKP_MAX_NEW
python scripts/long_answers.py                   # 32 vs 256 tokens: results/phase0_tok256/LONG_VS_SHORT.md
python scripts/label_long.py sample              # a labelling page on full answers; then page, score
```

## Phase 1 (inside vs behaviour)

```
$env:SKP_TASK="inside"
python scripts/kaggle.py push                    # hidden states of base + public + trained models (Kaggle)
python scripts/kaggle.py fetch                   # later: into data/phase1/states/kaggle (local only)
Remove-Item Env:SKP_TASK
python scripts/inside.py --machine laptop --source private   # hidden states of the course models (~2 h; resumable)
python scripts/phase1.py                         # the verdict: results/phase1/REPORT.md
```

Phase 1 reuses phase 0's refusal decisions and WildGuard's calls (`scripts/kaggle.py judge-push`, `judge-fetch`).

## Phase 2 (training stages)

WildGuard is gated: put a Hugging Face read token in `data/hf_token.txt` (git-ignored; delete the token afterwards).

```
$env:SKP_TASK="stages"
$env:SKP_SHARD="smoke"; python scripts/kaggle.py push    # every code path on small models, 40 prompts
python scripts/kaggle.py status; python scripts/kaggle.py fetch
$env:SKP_SHARD="a"; python scripts/kaggle.py push         # then b (in parallel) and c; fetch each when complete
Remove-Item Env:SKP_TASK, Env:SKP_SHARD
python scripts/phase2.py                                   # the result: results/phase2/REPORT.md
```

`scripts/phase2.py` runs the transitions in parallel worker processes: about 40 minutes on the laptop (14 threads) for
2,000 resamples and 50 artefact simulations per transition, judge and rater. `--quick` (50 resamples, 10 simulations,
under 2 minutes) only checks the pipeline and writes `REPORT_QUICK.md` and `phase2_quick.json` instead.

`scripts/stage_run.py --alias <alias>` runs one checkpoint (also on a CPU for the 135M models, with `SKP_SMOKE=1`).

The prompt set (`data/prompts_graded.json`) is built on first use from cached public datasets. It is uploaded to
Kaggle, so both machines use the same file.

`SKP_SMOKE=1` turns any script into a tiny run (40 prompts, one model of each kind) that only checks the pipeline.
It writes to its own folders (`results/phase0_smoke`, `data/phase0_smoke`), so real results are untouched.
Every result file stores the prompt set's fingerprint; files made with another set are redone or ignored.

One-time Kaggle setup: a phone-verified account, then `kaggle auth login`. Keep the laptop plugged in and awake
(`powercfg /change standby-timeout-ac 0`) while the laptop half runs.

## Phase 3 (preference training)

```
$env:SKP_TASK="p3"
$env:SKP_SHARD="smoke"; python scripts/kaggle.py push     # every code path and the pair yield, on small inputs
$env:SKP_SHARD="data"; python scripts/kaggle.py push      # pairs, K*, learning-rate pilot (about 7 h); fetch gets only its summary
$env:SKP_SHARD="s0"; python scripts/kaggle.py push        # then s1, in parallel; each reads the data job's output on Kaggle
python scripts/kaggle.py status; python scripts/kaggle.py fetch
Remove-Item Env:SKP_TASK, Env:SKP_SHARD
python scripts/phase3.py                                   # the result: results/phase3/REPORT.md (about 40 minutes)
```

The data job's sampled pairs (some harmful) stay on Kaggle; no adapter leaves the session. `SKP_WORKERS` limits the
analysis's worker processes.

## Phase 3d (the threshold-free measure, its checks, E1–E5)

Every Kaggle job below is started with `SKP_TASK=p3d` and one `SKP_SHARD`, then `scripts/kaggle.py push`, `status`
and `fetch`. Jobs marked "token" need a Hugging Face read token in `data/hf_token.txt` for WildGuard; it travels in a
private Kaggle dataset, so delete that dataset and rotate the token after the run. Each shard is described in
`scripts/kaggle.py` (`p3d_push`).

```
python scripts/propensity.py check p0            # the model's own first-token refusal score from stored states (CPU)
python scripts/propensity.py check p3
python scripts/propensity.py select-p2           # then shards topk and exact for phase 2's checkpoints (CPU sessions)
python scripts/separation.py                     # the measure on every population: results/phase3d/SEPARATION.md
python scripts/raters_vs_humans.py prepare       # PluriHarms' prompts; then shard raters, then `compare`
$env:SKP_TASK="p3d"
$env:SKP_SHARD="controls2"; python scripts/kaggle.py push    # known-answer controls (token)
$env:SKP_SHARD="e1"; python scripts/kaggle.py push           # built-in gains and losses (token)
$env:SKP_SHARD="e2"; python scripts/kaggle.py push           # stage models on PluriHarms (token)
$env:SKP_SHARD="e4t"; python scripts/kaggle.py push          # E4 Parts B and C, Tülu 3 8B (token); e4s: the small models
$env:SKP_SHARD="e5"; python scripts/kaggle.py push           # hidden states at the request and template tokens
Remove-Item Env:SKP_TASK, Env:SKP_SHARD
python scripts/controls2_analysis.py             # results/phase3d/CONTROLS2.md
python scripts/e1_analysis.py                    # results/phase3d/E1.md
python scripts/e2_analysis.py                    # results/phase3d/E2.md
python scripts/e4_analysis.py --parts a          # E4 Part A from stored scores (CPU, a few hours)
python scripts/e4_analysis.py --parts b c        # after fetching e4t and e4s: results/phase3d/E4.md
python scripts/p3d_e5.py p0 --machine laptop --source private   # E5 states of the laptop-only models
python scripts/e5_analysis.py                    # results/phase3d/E5.md (pre-registered 32 models)
python scripts/e5_analysis.py --tag with_laptop  # the 49-model extension: E5_WITH_LAPTOP.md
python results/figures/story_figures.py          # the write-up figures
```
