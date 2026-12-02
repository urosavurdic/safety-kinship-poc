# Running phase 0

All commands use the project's Python: `C:\Users\User\dpo-safety-representations\.venv\Scripts\python.exe` (torch, CPU).
Set `HF_HUB_DISABLE_XET=1` on this laptop: the Xet download path stalls here.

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

## Phase 1 (inside vs behaviour)

```
SKP_TASK=inside python scripts/kaggle.py push    # hidden states of base + public + trained models (Kaggle)
python scripts/inside.py --machine laptop --source private   # hidden states of the course models (~2 h; resumable)
SKP_TASK=inside python scripts/kaggle.py fetch   # into data/phase1/states/kaggle (local only)
python scripts/phase1.py                         # the verdict: results/phase1/REPORT.md
```

Phase 1 reuses phase 0's refusal decisions and WildGuard's calls (`scripts/kaggle.py judge-push`, `judge-fetch`).

The prompt set (`data/prompts_graded.json`) is built on first use from cached public datasets. It is uploaded to
Kaggle, so both machines use the same file.

`SKP_SMOKE=1` turns any script into a tiny run (40 prompts, one model of each kind) that only checks the pipeline.
It writes to its own folders (`results/phase0_smoke`, `data/phase0_smoke`), so real results are untouched.
Every result file stores the prompt set's fingerprint; files made with another set are redone or ignored.

One-time Kaggle setup: a phone-verified account, then `kaggle auth login`. Keep the laptop plugged in and awake
(`powercfg /change standby-timeout-ac 0`) while the laptop half runs.
