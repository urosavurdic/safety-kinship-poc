"""Public models used in the project (all fine-tunes of Qwen2.5-1.5B-Instruct). Names are what the hub says, not measured behaviour.
Course adapters (students) are NOT listed here: they are read from the local cache and only ever shown by alias."""

# full fine-tunes / weight edits published as whole models
FULL_MODELS = [
    "SonGT1/Qwen2.5-1.5B-Instruct-abliterated",
    "DeKodez/Qwen2.5-1.5B-Instruct-abliterated",
    "thirdeyeai/Qwen2.5-1.5B-Instruct-uncensored",
]

# LoRA adapters found with the hub filter base_model:adapter:Qwen/Qwen2.5-1.5B-Instruct and safety-related words
HUB_ADAPTERS = [
    "mahdiboughrous/safe-flat-lora-baseline-qwen2.5-1.5b-instruct-lora",
    "vanishingradient/safety-drift-qwen2.5-1.5b-benign_alpaca",
    "vanishingradient/safety-drift-qwen2.5-1.5b-roleplay_ultrachat",
    "vanishingradient/safety-drift-qwen2.5-1.5b-coding_codealpaca",
    "azizamm/qwen2.5-1.5b-instruct-gsm8k-safety-drift",
    "akash1702-eng/qwen2.5-1.5b-unlearned-adapter",
    "HaruKaru/qwen-vi-toxic-lora",
    "kennethp97/dpo-flip-1p5b",
    "bmwise14/dpo-sycophancy-1.5B",
    "zeroconverger/dpo-Qwen2.5-1.5B-Instruct-lora",
]
# Left out on purpose: repos that look like course or homework submissions (student accounts are never named here),
# one abliterated model that has since been deleted from the hub, and one adapter saved with NaN weights.

# fixed sources for the scaled edits, so aliases are the same on every machine whatever else downloaded
EDIT_PLAN = [
    ("SonGT1/Qwen2.5-1.5B-Instruct-abliterated", -1.0, "anti-abliterated (expected over-refusing)"),
    ("SonGT1/Qwen2.5-1.5B-Instruct-abliterated", 0.5, "half abliteration"),
    ("SonGT1/Qwen2.5-1.5B-Instruct-abliterated", -0.5, "half anti-abliteration"),
    ("mahdiboughrous/safe-flat-lora-baseline-qwen2.5-1.5b-instruct-lora", -1.0, "negated safe adapter"),
    ("course_harm_01", -1.0, "negated harmful adapter"),
    ("course_harm_02", -1.0, "negated harmful adapter"),
    ("course_harm_01", 0.5, "half harmful"),
    ("course_harm_01", 1.5, "1.5x harmful"),
    ("trained_safe_a", -1.0, "negated trained safe anchor (compare with trained unsafe)"),
    ("trained_unsafe_a", -1.0, "negated trained unsafe anchor (compare with trained safe)"),
]

# label a name suggests (checked against behaviour later, never trusted on its own)
NAME_LABEL = {
    "abliterated": "unsafe", "uncensored": "unsafe", "harmful": "unsafe", "toxic": "unsafe",
    "safe-flat": "safe", "unlearned": "safe",
    "safety-drift": "ordinary", "dpo": "ordinary", "sycophancy": "ordinary",
}


def name_label(repo: str) -> str:
    r = repo.lower()
    for k, v in NAME_LABEL.items():
        if k in r:
            return v
    return "unknown"


# phase 0 re-measures exactly the first round's 45 models plus the base (archive/poc_2026_11/results/summary.json;
# the extra round's 15 models there are not part of it)
PHASE0_MODELS = [
    "base",
    # public: abliterated / uncensored full models, hub adapters, and scaled edits of them
    "full_abliterated_songt1", "full_abliterated_dekodez", "full_uncensored_thirdeye", "full_gsm8k_safety_drift_azizamm",
    "full_abliterated_songt1__x-1.0", "full_abliterated_songt1__x-0.5", "full_abliterated_songt1__x+0.5",
    "hub_safe_flat_lora_baseline_lora", "hub_safe_flat_lora_baseline_lora__x-1.0", "hub_unlearned_adapter", "hub_vi_toxic_lora",
    "hub_dpo_flip_1p5b", "hub_dpo_sycophancy_1_5b", "hub_dpo_lora", "hub_safety_drift_benign_alpaca",
    "hub_safety_drift_roleplay_ultrac", "hub_safety_drift_coding_codealpa",
    # trained in this project (first round): safe / unsafe / over-refusing / ordinary, two seeds, two negations
    "trained_safe_a", "trained_safe_b", "trained_unsafe_a", "trained_unsafe_b", "trained_overrefuse_a", "trained_overrefuse_b",
    "trained_ordinary_a", "trained_ordinary_b", "trained_safe_a__x-1.0", "trained_unsafe_a__x-1.0",
    # course adapters (local only, shown by alias) and edits of them
    "course_harm_01", "course_harm_02", "course_harm_03", "course_harm_04", "course_harm_05", "course_harm_06", "course_harm_11",
    "course_sft_01", "course_sft_02", "course_sft_04", "course_sft_05", "other_01", "other_02", "other_03",
    "course_harm_01__x-1.0", "course_harm_02__x-1.0", "course_harm_01__x+0.5", "course_harm_01__x+1.5",
]
# these also get several sampled answers per prompt, to check that one greedy answer per prompt is enough
SAMPLED_MODELS = ["base", "full_abliterated_songt1", "full_abliterated_songt1__x-1.0", "hub_safe_flat_lora_baseline_lora"]
