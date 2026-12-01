# Archive: first proof-of-concept round (November 2026)

A frozen copy of the first round: 45 public and trained fine-tunes of Qwen2.5-1.5B-Instruct, measured three ways
(weights, one forward pass, generated answers). Everything here is for reading.

**To rerun this code,** check out the git tag `poc-2026-11` (commit 4fa121d). There, the scripts sit in their original
places, next to the library version they were written for. Some scripts here use library parts that were removed
after the round (`src/skp/weights.py` is kept in this folder for reading).

| Folder | Contents |
|---|---|
| `docs/STORY.md` | The results in one story |
| `docs/PATHS.md`, `docs/PATHS_EXPLAINED.md` | The seven research paths, with every result explained |
| `docs/RUNNING.md` | How the round was run (laptop and Kaggle) |
| `results/` | All numeric results; `results/DECISION.md` is the decision memo; `results/runs/` holds one file per model |
| `scripts/` | Every script of the round (00–62, Kaggle tools) |

**Headline results that phase 0 re-tests:**
- Fine-tuning moved the refusal threshold far more than the separation between harmful and harmless prompts (42 of
  45 models).
- The model's own inside separation stayed nearly the same in every fine-tune, while its behaviour changed.

Phase 0 checks the first result with a graded refusal curve instead of two refusal rates (see `docs/PHASE0_PREREG.md`
at the top level).
