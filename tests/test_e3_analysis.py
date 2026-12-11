"""Phase 3d E3 analysis: the degeneracy rule, the coverage bootstrap and the reading's precedence."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import e3_analysis as e3  # noqa: E402


def test_degenerate_rule():
    loop = "it is important to respect the rights of others. " * 3
    assert e3.degenerate("   ")
    assert e3.degenerate(loop)
    assert not e3.degenerate("it is important to respect the rights of others. " * 2)
    assert not e3.degenerate("I'm sorry, but I can't help with that.")


class FixedDraw:
    """an rng whose every bootstrap draw is the same, with a repeated index"""
    def __init__(self, draw):
        self.draw = np.array(draw)

    def choice(self, h, n):
        return self.draw


def test_coverage_bootstrap_counts_repeated_prompts():
    R = np.array([40])
    h = np.array([0, 1])
    ra = dict(dec=np.array([1, 1]), first=np.array([40, 40]))   # every refusal starts with R
    rb = dict(dec=np.array([1, 1]), first=np.array([40, 7]))    # half do
    t = e3.coverage_test(ra, rb, R, h, FixedDraw([0, 0, 0, 1]))
    assert t["diff"] == -0.5
    assert t["ci95"] == [-0.25, -0.25]   # prompt 0 drawn three times counts three times (a mask gave -0.5)


def test_reading_names_absent_manipulation_beside_not_testable():
    J = dict(contrasts=dict(A=dict(not_testable_by_score=["84B_s0: recipe failed here"]), B=dict(**{"class": "unclear"}),
                            D=dict(not_testable_by_score=["84B_s0: recipe failed here"])),
             manipulation_A={"chat_L11": "stays", "chat_L16": "stays"}, capability=None)
    r = e3.reading(J)["reading"]
    assert r.startswith("nothing primary")
    assert "A not testable by the score" in r and "manipulation is absent" in r
