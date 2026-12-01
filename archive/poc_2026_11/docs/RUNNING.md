# Running the PoC: laptop and Kaggle in parallel

The two machines split the work, so nothing runs twice:

| Machine | Runs | Why |
|---|---|---|
| Laptop (CPU) | Base model, course adapters (by alias) and their edits, L1 weights for every model, analysis | The course adapters stay local |
| Kaggle (free T4 GPU) | Public models: abliterated, uncensored, hub safety adapters and their edits | Generation is ~20x faster on a GPU, and Kaggle measures real GPU times for the cost estimate |

Results are saved per model. `fetch` adds Kaggle's models next to the laptop's and never overwrites them.

## One-time setup

You need neither a GitHub token nor a Hugging Face token. The code reaches Kaggle as a **private Kaggle dataset**,
and every model and prompt set used is public.

1. **Kaggle account with phone verification.** Phone verification is required for GPU and internet. In your
   Kaggle account settings, verify your phone number if it isn't verified yet.
2. **Log the Kaggle command-line tool in, once.** In PowerShell run:
   ```
   & "$env:APPDATA\Python\Python311\Scripts\kaggle.exe" auth login
   ```
   A browser tab opens. Approve it, then close the tab.

   **Alternative:** in Kaggle settings, under API, create a token and save its text in a file
   `C:\Users\User\.kaggle\access_token`.
3. **Keep the laptop awake while plugged in,** otherwise the overnight run pauses. In PowerShell run:
   ```
   powercfg /change standby-timeout-ac 0
   ```

## Run

```
python scripts/70_kaggle.py push      # uploads code + prompts + base directions (private), starts the T4 job
python scripts/70_kaggle.py status    # running / complete / error
python scripts/70_kaggle.py fetch     # downloads the results into results/runs (adds, never overwrites)
```

The laptop job is just `python scripts/20_run.py` and is resumable. Then:

```
python scripts/30_judge.py      # second refusal judge (Minos) on all generations
python scripts/10_weights.py    # L1 weight features for every model
python scripts/50_analyse.py    # results/summary.md
python scripts/55_checks.py     # controls and E6 (then 56-61, see the README)
python scripts/60_cost.py       # results/cost_sheet.md
```

Training on Kaggle: `python scripts/70_kaggle.py push train` (the 8 anchors) or `push extra` (second dataset, DPO pairs,
breeding children). Training uses micro-batches (`SKP_MB`, default 2) so long prompts fit a T4. An adapter that still
runs out of memory is skipped, not fatal. If a download breaks, rerun `kaggle kernels output ... -p data/kaggle/out_extra`
(it resumes), then `python scripts/70_kaggle.py ingest extra`.

What a Kaggle run uses: about 1–2 GPU-hours of the ~30 weekly free hours (my estimate). It installs nothing, uses
Kaggle's own torch, and stops early if no GPU is attached.
