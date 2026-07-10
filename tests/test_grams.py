"""Gram extraction: sliding window, stop set, and mixed-text boundaries.

Behavior anchors ported from the source platform's `_query_grams` unit tests,
plus new coverage for mixed CJK/latin/emoji boundaries and short input.
"""
from __future__ import annotations

import re

from gram_recall import grams

_CJK_ONLY = re.compile(r"[一-鿿]+")


# ── ported anchors ───────────────────────────────────────────────────

def test_grams_extracts_names_and_skips_stopwords():
    g = grams("我想起草药贩之前说过什么")
    assert "草药贩" in g and "草药" in g
    assert "什么" not in g and "之前" not in g and "想起" not in g


def test_grams_empty_for_non_cjk_or_short():
    assert grams("ok go!") == set()
    assert grams("好") == set()  # a single CJK char cannot form a 2-gram


# ── mixed-text boundaries (new) ──────────────────────────────────────

def test_grams_never_span_a_latin_boundary():
    g = grams("康拉德说hello你好世界")
    assert "康拉德" in g and "世界" in g and "你好世" in g
    # Latin letters split the run: no gram bridges 说↔你 or contains a letter.
    assert "说你" not in g
    assert all(_CJK_ONLY.fullmatch(x) for x in g)


def test_grams_emoji_and_punctuation_break_runs():
    g = grams("康拉德😀沼泽,石桥渡")
    assert {"康拉德", "沼泽", "石桥渡"} <= g
    assert "德沼" not in g and "泽石" not in g  # emoji / comma cut the run
    assert all(_CJK_ONLY.fullmatch(x) for x in g)


def test_lone_cjk_between_latin_is_dropped():
    # 村 and 找 are isolated single ideographs; no run of length >= 2 exists.
    assert grams("go 村 to 找 now") == set()


def test_grams_contains_both_bigrams_and_trigrams():
    g = grams("康拉德")
    assert g == {"康拉", "拉德", "康拉德"}
