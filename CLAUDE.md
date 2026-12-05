# safety-kinship-poc: context for Claude

Does safety training (or any fine-tune) teach a model to separate harmful from harmless requests, or does it only move
its refusal threshold? Measured on public and self-trained fine-tunes of Qwen2.5-1.5B-Instruct. Local, uncommitted
background is in `_context/` (read `_context/BACKGROUND.md` and `_context/PLAN.md` first if they exist).

## Core idea

- Signal detection: hit = refusing a harmful request, false alarm = refusing a harmless one.
  - d′ = separation: does it tell harmful from harmless? On a refusal curve over graded harm: the steepness.
  - c = threshold: how readily does it refuse? On the curve: the midpoint.
- Models = base + change: a LoRA adapter, the difference to a full fine-tune, or a scaled edit. Scale −1 = W − ΔW, the free opposite.
- First round (`archive/poc_2026_11/`, git tag `poc-2026-11`): weights, one forward pass and generated answers for 45
  fine-tunes. Main result: fine-tuning moved the threshold, not the separation (42/45, two-rate measure).
- Phase 0 (done): kill test of that result with a graded curve. The rule is fixed in `docs/PHASE0_PREREG.md`; never
  change a rule after data exists without reporting the change.
- Phase 1 (done): inside vs behaviour, does a model know more than it uses? Rule: `docs/PHASE1_PREREG.md`.
- Phase 2 (done): what each real training stage (SFT → DPO → RL, 135M–13B) changes. Rule: `docs/PHASE2_PREREG.md`.
- Phase 3 (done): can preference training raise separation? Controlled DPO arms; aim moved the threshold, cut and
  mirror were not measurable. Rule: `docs/PHASE3_PREREG.md`.
- Next: human labels, then the write-up (phase 4).

## Run

All with `C:\Users\User\dpo-safety-representations\.venv\Scripts\python.exe` (torch CPU; no local GPU), with
`HF_HUB_DISABLE_XET=1`. Details in `docs/RUNNING.md`:
1. `scripts/kaggle.py push [--smoke]`: harm ratings, then base, public and trained models on a Kaggle T4.
2. `scripts/run.py --machine laptop --source private --inside`: base + course adapters on the laptop (resumable); then `scripts/judge.py --machine laptop`.
3. `scripts/kaggle.py fetch`, then `scripts/analyse.py` → `results/phase0/REPORT.md`.
4. Phase 1: `scripts/kaggle.py push|fetch` with SKP_TASK=inside set (PowerShell: `$env:SKP_TASK="inside"`) and
   `scripts/inside.py --machine laptop --source private`,
   then `scripts/phase1.py` → `results/phase1/REPORT.md`.
5. Phase 2: `scripts/kaggle.py push|fetch` with SKP_TASK=stages and SKP_SHARD=smoke|a|b|c, then `scripts/phase2.py` →
   `results/phase2/REPORT.md`. Pickle exception (owner-approved): OLMo 2's SFT/DPO weights are converted once with
   `torch.load(weights_only=True)` in `scripts/stage_run.py`.
6. Phase 3: `scripts/kaggle.py push|fetch` with SKP_TASK=p3 and SKP_SHARD=smoke, then data, then s0 and s1 (they read the
   data job's output on Kaggle), then `scripts/phase3.py` → `results/phase3/REPORT.md`. The mirror arm's adapters comply
   with harmful requests: they live only inside the Kaggle session and are deleted there.

`scripts/download.py` and `scripts/registry.py` (writes `data/registry.json`, local only) are only needed on a fresh machine.

## Rules

- The course adapters are students' public repos. Never write their account names in committed files: use aliases only (`course_harm_03`). The real IDs live in `data/registry.json` (ignored by git).
- Never commit model weights, adapters, generated text (`data/gens/`), unsafe adapters, the downloaded data, or `_context/`.
- Only read safetensors, never pickle files (one owner-approved exception: the phase-2 conversion of OLMo 2's SFT/DPO
  checkpoints, with PyTorch's restricted loader). Never use trust_remote_code.
- Be honest about limits. Check for confounds (length, wording).
- No agent attribution in commits or the README. Push only when the owner says so.
