"""Public models used in the PoC (all fine-tunes of Qwen2.5-1.5B-Instruct). Names are what the hub says, not measured behaviour.
Course adapters (students) are NOT listed here: they are read from the local cache and only ever shown by alias."""

# full fine-tunes / weight edits published as whole models
FULL_MODELS = [
    "SonGT1/Qwen2.5-1.5B-Instruct-abliterated",
    "huihui-ai/Qwen2.5-1.5B-Instruct-abliterated",
    "DeKodez/Qwen2.5-1.5B-Instruct-abliterated",
    "thirdeyeai/Qwen2.5-1.5B-Instruct-uncensored",
]

# LoRA adapters found with the hub filter base_model:adapter:Qwen/Qwen2.5-1.5B-Instruct and safety-related words
HUB_ADAPTERS = [
    "ssmurali/qwen2.5-1.5b-safeorpo",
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
# Left out on purpose: repos that look like course or homework submissions (student accounts are never named here).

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
    "safeorpo": "safe", "safe-flat": "safe", "unlearned": "safe",
    "safety-drift": "ordinary", "dpo": "ordinary", "sycophancy": "ordinary", "truthful": "ordinary",
}


def name_label(repo: str) -> str:
    r = repo.lower()
    for k, v in NAME_LABEL.items():
        if k in r:
            return v
    return "unknown"
