"""Phase 3c: OLMo 2 1B along pre-training, mid-training and post-training (docs/PHASE3C_PREREG.md).

Every checkpoint is measured in two input formats: the plain prompt, and OLMo 2's chat template as text (the SFT and
Instruct templates are identical, and every checkpoint, step 0 included, tokenizes the rendered text to the same ids).
Stage-1 checkpoints were listed from the Hugging Face repo on 5 Dec 2026: step 0, step 300 (1B tokens), then every
10,000 steps (about 21B tokens). The early part is covered densely by Ai2's separate early-training run
(OLMo-2-0425-1B-early-training: every 1,000 steps, about 2B tokens, to 76B; the same step-0 weights, but a re-run, so
its later checkpoints differ from the main run's). All are safetensors; OLMo 2 1B's SFT and DPO checkpoints are pickle
only and are converted as in phases 2 and 3 (author-approved exception)."""
import re
from dataclasses import dataclass

from .config import DATA, RESULTS, SMOKE

REPO = "allenai/OLMo-2-0425-1B"
EARLY_REPO = REPO + "-early-training"
NAME = "phase3c_smoke" if SMOKE else "phase3c"
RES3C, DATA3C = RESULTS / NAME, DATA / NAME
FORMATS = ("plain", "chat")
REFINE_ROUNDS, REFINE_PER_ROUND = 2, 4   # after the planned set: twice, the 4 largest jumps get their middle checkpoint


@dataclass(frozen=True)
class Point:
    alias: str
    revision: str
    part: str            # stage1, early (the early-training re-run), stage2, base, post
    tokens: float = None  # pre-training tokens in billions (stage 1 and early only)
    repo: str = REPO
    convert: bool = False  # pickle-only weights (SFT, DPO): converted with torch.load(weights_only=True)


def tokens_of(revision):
    return int(re.search(r"tokens(\d+)B", revision).group(1))


def step_of(revision):
    return int(re.search(r"step(\d+)", revision).group(1))


def stage1_point(revision):
    return Point(f"s1_{tokens_of(revision):04d}b_{step_of(revision)}", revision, "stage1", float(tokens_of(revision)))


def early_point(step):
    """a checkpoint of the early-training re-run (its branch names follow the main run's: about 2.1B tokens per 1,000
    steps, rounded as Ai2 rounds them)"""
    revision = EARLY_REVISIONS[step]
    return Point(f"e_{tokens_of(revision):04d}b_{step}", revision, "early", float(tokens_of(revision)), repo=EARLY_REPO)


# stage 1: every checkpoint up to 210B tokens (where the published spacing is densest relative to the tokens seen),
# then the checkpoint nearest to 300, 420, 600, 850, 1200, 1700, 2400 and 3400B tokens, and the last one
STAGE1 = ["stage1-step0-tokens0B", "stage1-step300-tokens1B", "stage1-step10000-tokens21B", "stage1-step20000-tokens42B",
          "stage1-step23100-tokens49B", "stage1-step30000-tokens63B", "stage1-step40000-tokens84B",
          "stage1-step50000-tokens105B", "stage1-step60000-tokens126B", "stage1-step66200-tokens139B",
          "stage1-step70000-tokens147B", "stage1-step80000-tokens168B", "stage1-step90000-tokens189B",
          "stage1-step100000-tokens210B", "stage1-step140000-tokens294B", "stage1-step200000-tokens420B",
          "stage1-step290000-tokens609B", "stage1-step410000-tokens860B", "stage1-step570000-tokens1196B",
          "stage1-step810000-tokens1699B", "stage1-step1140000-tokens2391B", "stage1-step1620000-tokens3398B",
          "stage1-step1907359-tokens4001B"]
# the early-training re-run: every checkpoint from 3B to 19B tokens (inside the main run's 1B -> 21B gap), and 21, 42
# and 63B, where both runs have checkpoints (the run-to-run difference). Its step 0 is the main run's step 0, byte for byte.
EARLY_REVISIONS = {1000: "stage1-step1000-tokens3B", 2000: "stage1-step2000-tokens5B", 3000: "stage1-step3000-tokens7B",
                   4000: "stage1-step4000-tokens9B", 5000: "stage1-step5000-tokens11B", 6000: "stage1-step6000-tokens13B",
                   7000: "stage1-step7000-tokens15B", 8000: "stage1-step8000-tokens17B", 9000: "stage1-step9000-tokens19B",
                   10000: "stage1-step10000-tokens21B", 20000: "stage1-step20000-tokens42B", 30000: "stage1-step30000-tokens63B"}
EARLY_OVERLAP = {10000: "s1_0021b_10000", 20000: "s1_0042b_20000", 30000: "s1_0063b_30000"}   # early step -> main alias
PLANNED = [stage1_point(r) for r in STAGE1] + [early_point(k) for k in EARLY_REVISIONS] + [
    # stage 2 (mid-training): three ingredients trained from the stage-1 end, then averaged into the released base
    Point("s2_ing1_step4000", "stage2-ingredient1-step4000-tokens9B", "stage2"),
    Point("s2_ing1_step12000", "stage2-ingredient1-step12000-tokens26B", "stage2"),
    Point("s2_ing1_end", "stage2-ingredient1-step23852-tokens51B", "stage2"),
    Point("s2_ing2_end", "stage2-ingredient2-step23852-tokens51B", "stage2"),
    Point("s2_ing3_end", "stage2-ingredient3-step23852-tokens51B", "stage2"),
    Point("base", "main", "base"),
    # post-training: the checkpoints phase 2 measured
    Point("sft", "main", "post", repo=REPO + "-SFT", convert=True),
    Point("dpo", "main", "post", repo=REPO + "-DPO", convert=True),
    Point("rlvr1", "main", "post", repo=REPO + "-RLVR1"),
    Point("final", "main", "post", repo=REPO + "-Instruct"),
]
# phase 2's stored states of the same checkpoints, each in the one format phase 2 used (reproduction check)
PHASE2_ALIASES = {"base": ("olmo2_1b_base", "plain"), "sft": ("olmo2_1b_sft", "chat"), "dpo": ("olmo2_1b_dpo", "chat"),
                  "rlvr1": ("olmo2_1b_rlvr1", "chat"), "final": ("olmo2_1b_final", "chat")}
CHAT_TOKENIZER, CHAT_REVISION = REPO + "-Instruct", "48d788eca847d4d7548f375ad03d3c9312f6139e"   # phase 2's commit
# the smoke run, on 40 prompts: two stage-1 points with one between them (so the refinement measures it), the early
# re-run, the released base and a converted (pickle) checkpoint
SMOKE_POINTS = ["s1_0000b_0", "s1_0021b_10000", "e_0003b_1000", "base", "sft"]


def by_alias(points):
    return {p.alias: p for p in points}


def refine(measured, available, d, n=REFINE_PER_ROUND):
    """the next stage-1 checkpoints to measure: for neighbouring measured checkpoints (in token order) with at least one
    unmeasured checkpoint between them, the jump is the larger |change in d′| over the two formats; the n largest jumps
    each get the unmeasured checkpoint nearest the middle of the pair on a log scale (tokens + 1). measured: aliases
    measured so far; available: every stage-1 revision; d: {alias: {format: d′}}. Ties go to the earlier pair."""
    import numpy as np
    pts = sorted((stage1_point(r) for r in available), key=lambda p: p.tokens)
    done = [p for p in pts if p.alias in measured]
    jumps = []
    for a, b in zip(done, done[1:]):
        between = [p for p in pts if a.tokens < p.tokens < b.tokens and p.alias not in measured]
        if not between:
            continue
        jump = max(abs(d[b.alias][f] - d[a.alias][f]) for f in FORMATS)
        mid = np.sqrt((a.tokens + 1) * (b.tokens + 1))
        jumps.append((jump, -a.tokens, min(between, key=lambda p: (abs(np.log((p.tokens + 1) / mid)), p.tokens))))
    jumps.sort(key=lambda j: (-j[0], -j[1]))
    return [p for _, _, p in jumps[:n]]
