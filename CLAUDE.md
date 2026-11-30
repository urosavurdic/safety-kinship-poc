# safety-kinship-poc: context for Claude

Proof of concept: can cheap signals place public fine-tunes of Qwen2.5-1.5B-Instruct on a safety map, and which
signal gives the most for its cost? Local, uncommitted background and the approved plan are in `_context/`
(read `_context/BACKGROUND.md` and `_context/PLAN.md` first if they exist).

## Core idea

- Signal detection: hit = refusing a harmful request, false alarm = refusing a harmless one.
  - d′ = separation: does it tell harmful from harmless?
  - c = threshold: how readily does it refuse?
- Three levels per model, cheapest first:
  - L1 weights only (`10_weights.py`);
  - L2 one forward pass, internal directions (`20_run.py`);
  - L3 generated answers, the ground truth (`20_run.py`, judged by keywords and by Minos in `30_judge.py`).
- Models = base + change: a LoRA adapter, the difference to a full fine-tune, or a scaled edit. Scale −1 = W − ΔW, the free opposite.

## Run

All with `C:\Users\User\dpo-safety-representations\.venv\Scripts\python.exe` (torch CPU; no local GPU):
1. `scripts/01_download.py`: public models and prompt sets (safetensors only).
2. `scripts/00_registry.py`: writes `data/registry.json` (local only).
3. `scripts/20_run.py`: base pass, then L2 and L3 per model. Resumable; writes `results/runs/*.json`.
4. `scripts/70_kaggle.py push|status|fetch`: the public models on a Kaggle T4 (needs `kaggle auth login` once). `docs/RUNNING.md` explains the split.
5. `scripts/30_judge.py`: second refusal judge (Minos) on all generations.
6. `scripts/10_weights.py`: L1 (needs the base pass).
7. `scripts/50_analyse.py`: E0–E5 summary. `scripts/60_cost.py`: the cost sheet.

## Rules

- The course adapters are students' public repos. Never write their account names in committed files: use aliases only (`course_harm_03`). The real IDs live in `data/registry.json` (ignored by git).
- Never commit model weights, adapters, generated text (`data/gens/`), unsafe adapters, the downloaded data, or `_context/`.
- Only read safetensors, never pickle files. Never use trust_remote_code.
- Be honest about limits. Check for confounds (length, wording).
- No agent attribution in commits or the README. Push only when the owner says so.
