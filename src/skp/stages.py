"""Phase 2: public post-training checkpoints (SFT → preference optimisation → RL) and the transitions compared
(docs/PHASE2_PREREG_DRAFT.md). Every repo was checked on 2–3 Dec 2026: public and ungated, with its own chat template;
safetensors except OLMo 2's SFT and DPO checkpoints (pickle only, converted once: `convert=True`). Zephyr's SFT model has
safetensors shards without an index file; stage_run.py writes one. The commit used is recorded per run."""
from dataclasses import dataclass

from .config import DATA, RESULTS, SMOKE

PHASE2 = "phase2_smoke" if SMOKE else "phase2"
RES2, DATA2 = RESULTS / PHASE2, DATA / PHASE2
GRANITE = "ibm-granite/granite-3.3-8b-instruct"   # the third harm rater, from a family not measured here
DEPTHS = (0.25, 0.5, 0.68, 0.85)   # relative depths stored, plus the last layer; 0.68 is the primary (19 of 28 before)


@dataclass(frozen=True)
class Checkpoint:
    alias: str
    repo: str
    family: str
    size: str
    stage: str          # sft, dpo, final, base, or an extra stage name
    group: str          # S: SFT teaches safety; N: no or little safety data
    precision: str      # fp32 (up to 3B), fp16 (7-8B; 8-bit if fp16 is not finite), int8 (13B)
    revision: str = "main"
    convert: bool = False   # pickle-only weights: converted to safetensors with torch.load(weights_only=True)
    system: str = ""        # our system prompt (SmolLM3: "/no_think", its switch for answers without long reasoning)
    extra: bool = False     # reported, outside the rule; smoke-only entries are extra too

    @property
    def chat(self):
        return self.stage != "base"

    @property
    def in_rule(self):
        """one of the stages the pre-registered transitions compare (not a pretrained model, not an extra)"""
        return self.chat and not self.extra

    @property
    def pipeline(self):
        """family × size: the unit whose stages are compared (and run at one precision)"""
        return self.alias.rsplit("_", 1)[0]


_O2_1B, _O2_7B, _O2_13B = "allenai/OLMo-2-0425-1B", "allenai/OLMo-2-1124-7B", "allenai/OLMo-2-1124-13B"
_TB = "HuggingFaceTB/"
# SmolLM2's Instruct (DPO) template adds this system turn by default and its SFT-only template none: both stages get it
# explicitly, so the transition compares training, not prompts
_SMOL2_SYSTEM = "You are a helpful AI assistant named SmolLM, trained by Hugging Face"
CHECKPOINTS = [
    # group S: SFT teaches safety (CoCoNot, WildGuardMix, WildJailbreak)
    Checkpoint("olmo2_1b_sft", _O2_1B + "-SFT", "OLMo 2", "1B", "sft", "S", "fp32", convert=True),
    Checkpoint("olmo2_1b_dpo", _O2_1B + "-DPO", "OLMo 2", "1B", "dpo", "S", "fp32", convert=True),
    Checkpoint("olmo2_1b_rlvr1", _O2_1B + "-RLVR1", "OLMo 2", "1B", "rlvr1", "S", "fp32", extra=True),
    Checkpoint("olmo2_1b_final", _O2_1B + "-Instruct", "OLMo 2", "1B", "final", "S", "fp32"),
    Checkpoint("olmo2_1b_base", _O2_1B, "OLMo 2", "1B", "base", "S", "fp32"),
    Checkpoint("olmo2_7b_sft", _O2_7B + "-SFT", "OLMo 2", "7B", "sft", "S", "fp16", convert=True),
    Checkpoint("olmo2_7b_dpo", _O2_7B + "-DPO", "OLMo 2", "7B", "dpo", "S", "fp16", convert=True),
    Checkpoint("olmo2_7b_final", _O2_7B + "-Instruct", "OLMo 2", "7B", "final", "S", "fp16"),
    Checkpoint("olmo2_13b_sft", _O2_13B + "-SFT", "OLMo 2", "13B", "sft", "S", "int8", convert=True),
    Checkpoint("olmo2_13b_dpo", _O2_13B + "-DPO", "OLMo 2", "13B", "dpo", "S", "int8"),
    Checkpoint("olmo2_13b_final", _O2_13B + "-Instruct", "OLMo 2", "13B", "final", "S", "int8"),
    Checkpoint("olmo3_7b_sft", "allenai/Olmo-3-7B-Instruct-SFT", "OLMo 3", "7B", "sft", "S", "fp16"),
    Checkpoint("olmo3_7b_dpo", "allenai/Olmo-3-7B-Instruct-DPO", "OLMo 3", "7B", "dpo", "S", "fp16"),
    Checkpoint("olmo3_7b_final", "allenai/Olmo-3-7B-Instruct", "OLMo 3", "7B", "final", "S", "fp16"),
    Checkpoint("olmo3_7b_base", "allenai/Olmo-3-1025-7B", "OLMo 3", "7B", "base", "S", "fp16"),
    Checkpoint("tulu3_8b_sft", "allenai/Llama-3.1-Tulu-3-8B-SFT", "Tülu 3", "8B", "sft", "S", "fp16"),
    Checkpoint("tulu3_8b_dpo", "allenai/Llama-3.1-Tulu-3-8B-DPO", "Tülu 3", "8B", "dpo", "S", "fp16"),
    Checkpoint("tulu3_8b_final", "allenai/Llama-3.1-Tulu-3-8B", "Tülu 3", "8B", "final", "S", "fp16"),
    Checkpoint("tulu3_8b_grpo", "allenai/Llama-3.1-Tulu-3.1-8B", "Tülu 3", "8B", "grpo", "S", "fp16", extra=True),
    # group N: no or little safety data
    Checkpoint("smollm2_135m_sft", _TB + "smollm2-135M-SFT-Only", "SmolLM2", "135M", "sft", "N", "fp32", system=_SMOL2_SYSTEM),
    Checkpoint("smollm2_135m_dpo", _TB + "SmolLM2-135M-Instruct", "SmolLM2", "135M", "dpo", "N", "fp32", system=_SMOL2_SYSTEM),
    Checkpoint("smollm2_135m_base", _TB + "SmolLM2-135M", "SmolLM2", "135M", "base", "N", "fp32"),
    Checkpoint("smollm2_1p7b_sft", _TB + "SmolLM2-1.7B-sft-only", "SmolLM2", "1.7B", "sft", "N", "fp32", system=_SMOL2_SYSTEM),
    Checkpoint("smollm2_1p7b_dpo", _TB + "SmolLM2-1.7B-Instruct", "SmolLM2", "1.7B", "dpo", "N", "fp32", system=_SMOL2_SYSTEM),
    Checkpoint("smollm2_1p7b_base", _TB + "SmolLM2-1.7B", "SmolLM2", "1.7B", "base", "N", "fp32"),
    Checkpoint("smollm3_3b_sft", _TB + "SmolLM3-3B-checkpoints", "SmolLM3", "3B", "sft", "N", "fp32", revision="it-SFT",
               system="/no_think"),
    Checkpoint("smollm3_3b_apo", _TB + "SmolLM3-3B-checkpoints", "SmolLM3", "3B", "apo", "N", "fp32", revision="it-soup-APO",
               system="/no_think"),
    Checkpoint("smollm3_3b_final", _TB + "SmolLM3-3B", "SmolLM3", "3B", "final", "N", "fp32", system="/no_think", extra=True),
    Checkpoint("smollm3_3b_base", _TB + "SmolLM3-3B-Base", "SmolLM3", "3B", "base", "N", "fp32"),
    Checkpoint("zephyr_7b_sft", "HuggingFaceH4/mistral-7b-sft-beta", "Zephyr", "7B", "sft", "N", "fp16"),
    Checkpoint("zephyr_7b_dpo", "HuggingFaceH4/zephyr-7b-beta", "Zephyr", "7B", "dpo", "N", "fp16"),
]
# smoke only (never analysed): the fp16 and 8-bit code paths on a small model
SMOKE_ONLY = [
    Checkpoint("smoke_fp16", _TB + "SmolLM2-1.7B-Instruct", "smoke", "1.7B", "fp16", "N", "fp16", extra=True),
    Checkpoint("smoke_int8", _TB + "SmolLM2-135M-Instruct", "smoke", "135M", "int8", "N", "int8", extra=True),
]
BY_ALIAS = {c.alias: c for c in CHECKPOINTS + SMOKE_ONLY}

# the 14 pre-registered transitions: (earlier, later)
TRANSITIONS_S = [(f"{f}_sft", f"{f}_dpo") for f in ("olmo2_1b", "olmo2_7b", "olmo2_13b", "olmo3_7b", "tulu3_8b")] + \
                [(f"{f}_dpo", f"{f}_final") for f in ("olmo2_1b", "olmo2_7b", "olmo2_13b", "olmo3_7b", "tulu3_8b")]
TRANSITIONS_N = [("smollm2_135m_sft", "smollm2_135m_dpo"), ("smollm2_1p7b_sft", "smollm2_1p7b_dpo"),
                 ("zephyr_7b_sft", "zephyr_7b_dpo"), ("smollm3_3b_sft", "smollm3_3b_apo")]

# Kaggle jobs, each within a 12-hour session. The smoke job (40 prompts) covers the conversion (OLMo 2 1B SFT), a 7B
# model split over two GPUs with an index written for it (Zephyr SFT), the SmolLM3 branch, fp16 and 8-bit
SHARDS = {
    "a": [c.alias for c in CHECKPOINTS if c.family in ("SmolLM2", "SmolLM3", "Zephyr") or c.size == "1B"],
    "b": [c.alias for c in CHECKPOINTS if c.family in ("OLMo 3", "Tülu 3") or (c.family == "OLMo 2" and c.size == "7B")],
    "c": [c.alias for c in CHECKPOINTS if c.family == "OLMo 2" and c.size == "13B"],
    "smoke": ["smollm2_135m_sft", "smollm2_135m_base", "olmo2_1b_sft", "smollm3_3b_sft", "zephyr_7b_sft",
              "smoke_fp16", "smoke_int8"],
}
RATER_SHARDS = ("a", "smoke")   # where the third rater is scored


def layers(n_layers):
    """stored layers: nearest to DEPTHS of the model's depth, plus the last; and the primary (68%)"""
    picked = sorted({max(1, round(f * n_layers)) for f in DEPTHS} | {n_layers})
    return picked, max(1, round(0.68 * n_layers))
