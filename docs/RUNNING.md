# Running phase 0

All commands use the project's Python: `C:\Users\User\dpo-safety-representations\.venv\Scripts\python.exe` (torch, CPU).
Set `HF_HUB_DISABLE_XET=1` on this laptop: the Xet download path stalls here.

## Who runs what

| Machine | Models | Why |
|---|---|---|
| Laptop (CPU) | base + the 18 course adapters and their edits | The course adapters never leave the laptop |
| Kaggle (free T4 GPU) | harm ratings, base + 17 public models + 10 trained models | Faster. The trained adapters are read from the earlier Kaggle training job's output, checked by checksum, so nothing is uploaded |

Each machine runs the base model, and every model is compared with the base on the same hardware.

## Steps

```
python scripts/kaggle.py push --smoke      # optional: a 20-minute end-to-end check on Kaggle first
python scripts/kaggle.py push              # the Kaggle half (about 2 GPU-hours)
python scripts/run.py --source private --inside   # the laptop half, in parallel (several hours; resumable)
python scripts/judge.py --machine laptop   # second judge on the laptop's answers
python scripts/kaggle.py status            # running / complete / error
python scripts/kaggle.py fetch             # download the Kaggle half (rerun if it breaks: it resumes)
python scripts/analyse.py                  # the verdict: results/phase0/REPORT.md
```

The prompt set (`data/prompts_graded.json`) is built on first use from cached public datasets. It is uploaded to
Kaggle, so both machines use the same file.

`SKP_SMOKE=1` turns any script into a tiny run (40 prompts, one model of each kind) that only checks the pipeline.
Point `SKP_DATA` and `SKP_RESULTS` at a scratch folder when you do this, so real results are untouched.

One-time Kaggle setup: a phone-verified account, then `kaggle auth login`. Keep the laptop plugged in and awake
(`powercfg /change standby-timeout-ac 0`) while the laptop half runs.
