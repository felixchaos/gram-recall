"""Regression tests for bugs found while extracting this library.

The headline fix is excerpt-anchor determinism: the source picked the match
anchor from `sorted(query_grams, key=len, reverse=True)`, whose same-length
ordering is set-iteration order — randomized per process by string hash seeding.
When a document contained several same-length query grams at different offsets,
the returned excerpt varied run to run. `_sort_grams` adds a lexicographic
tiebreak so the anchor, the ranking, and `matched_grams` are all deterministic.

These tests re-run the library under several PYTHONHASHSEED values in
subprocesses and assert byte-identical output.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
_SEEDS = ["0", "1", "2", "7", "12345", "random"]


def _run(code: str) -> list[str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(SRC) + os.pathsep + env.get("PYTHONPATH", "")
    outputs = []
    for seed in _SEEDS:
        env["PYTHONHASHSEED"] = seed
        r = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True, text=True, env=env, check=True,
        )
        outputs.append(r.stdout)
    return outputs


_EXCERPT_CODE = """
from gram_recall import excerpt
# Two length-3 query grams (菲奥娜, 银怀表) appear at different offsets; a naive
# set-order anchor would flip between them across hash seeds.
text = "零" * 300 + "菲奥娜" + "一" * 300 + "银怀表" + "零" * 300
print(excerpt(text, "菲奥娜和银怀表"))
"""

_RANK_CODE = """
from gram_recall import recall
docs = [
    ("a", "康拉德在石桥渡"),
    ("b", "破晓村的亨丽埃特"),
    ("c", "沼泽里的黑色金属造物"),
]
r = recall("康拉德 亨丽埃特 黑色金属造物 石桥渡", docs)
print([(x.id, x.score, x.matched_grams, x.excerpt) for x in r])
"""


def test_excerpt_anchor_is_deterministic_across_hash_seeds():
    outs = _run(_EXCERPT_CODE)
    assert len(set(outs)) == 1, f"excerpt varied across hash seeds: {set(outs)!r}"
    # Anchor is the lexicographically-smallest longest gram that appears (菲奥娜).
    assert "菲奥娜" in outs[0]


def test_ranking_and_matched_grams_deterministic_across_hash_seeds():
    outs = _run(_RANK_CODE)
    assert len(set(outs)) == 1, f"ranking varied across hash seeds: {set(outs)!r}"


def test_matched_grams_order_is_longest_first_then_lexical():
    from gram_recall import score
    # 石桥渡 (len 3) before 纹章 (len 2); deterministic within a single process too.
    res = score("石桥渡的纹章", [("x", "石桥渡记载了纹章")])
    assert res and res[0].matched_grams == ("石桥渡", "纹章")
