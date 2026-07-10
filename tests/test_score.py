"""Scoring core: rare-gram overlap, df filter, nested dedup, and the floor.

Behavior anchors ported from the source platform's `_score_events` unit tests.
The source built each document's searchable text from summary + location +
participants; this library takes the flattened text directly, so the fixture
flattens the same fields the same way.
"""
from __future__ import annotations

import pytest

from gram_recall import ScoredDoc, score


def _flat(summary: str, location: str = "", participants=()) -> str:
    parts = [summary]
    if location:
        parts.append(location)
    parts.extend(participants)
    return " ".join(parts)


# Note the df semantics: with 5 documents df_cap = max(2, int(5 * 0.25)) = 2, so
# a gram in more than 2 documents is treated as too common. Names are kept rare
# (<= 2 documents) so they stay recall signals.
_EVENTS = [
    (1, _flat("玩家在破晓村向斗篷商人打听纹章的来历,对方提到石桥渡的老渡口守", "破晓村", ["斗篷商人"])),
    (2, _flat("玩家帮亨丽埃特搬运木柴,不小心露出了超出常人的力气", "破晓村", ["亨丽埃特"])),
    (3, _flat("玩家在沼泽中央的歪脖子柳树根部拔出黑色金属造物", "沼泽")),
    (4, _flat("玩家与康拉德结为搭档,他提出三个合作条件", "石桥渡", ["康拉德"])),
    (5, _flat("夜探沼泽时惊动了水下的大体量存在,它与玩家对峙后沉回黑暗", "沼泽")),
]


# ── ported anchors ───────────────────────────────────────────────────

def test_rare_name_recalls_right_events():
    res = score("亨丽埃特会不会记得我?", _EVENTS)
    assert res, "a rare name should recall"
    assert all("亨丽埃特" in sd.text for sd in res)


def test_single_bigram_never_recalls():
    # 木柴 appears only in event 2, but score 2 < floor 3.
    assert score("木柴", _EVENTS) == []


def test_common_gram_df_filtered():
    # 玩家 appears in every event (df = 100%) -> filtered, no recall at all.
    assert score("玩家", _EVENTS) == []


def test_nested_grams_not_double_counted():
    # 康拉德 recalls; its nested 康拉/拉德 are not scored again -> score == 3.
    res = score("康拉德", _EVENTS)
    assert res and res[0].score == 3
    assert res[0].matched_grams == ("康拉德",)


def test_location_and_participants_are_searchable():
    res = score("回石桥渡找人", _EVENTS)
    assert res, "text flattened from location/participants must match"
    assert any("石桥渡" in sd.text for sd in res)


def test_score_ordering_high_first():
    res = score("康拉德和沼泽里的黑色金属造物", _EVENTS)
    assert len(res) >= 2
    assert res[0].score >= res[-1].score


def test_no_docs_or_no_grams_empty():
    assert score("康拉德", []) == []
    assert score("", _EVENTS) == []


# ── doc shapes and ids (new) ─────────────────────────────────────────

def test_bare_string_docs_get_positional_ids():
    res = score("康拉德", ["无关内容", "康拉德在这里", "别的事"])
    assert len(res) == 1
    assert res[0].id == 1 and isinstance(res[0], ScoredDoc)


def test_tuple_docs_preserve_arbitrary_ids():
    res = score("康拉德", [("uuid-xyz", "康拉德出现了")])
    assert res and res[0].id == "uuid-xyz"


def test_bad_doc_shape_raises_type_error():
    with pytest.raises(TypeError):
        score("康拉德", [123])  # type: ignore[list-item]
    with pytest.raises(TypeError):
        score("康拉德", [("a", "b", "c")])  # type: ignore[list-item]


# ── single-pool ranking: the fixed short-circuit semantics (new) ─────

def test_single_pool_ranks_strong_above_weak():
    """One pool, one ranking: a strong match outranks a weak one regardless of
    which source it came from. The source platform had a bug where scoring pools
    separately and short-circuiting on the first non-empty pool let a weak item
    outrank a strong one; a single pool makes that impossible by construction."""
    docs = [
        ("weak", "他们在会面室里谈到了康拉德"),          # 康拉德 only -> 3
        ("strong", "康拉德在石桥渡提起了纹章的来历"),      # 康拉德 + 石桥渡 + 纹章 -> 8
    ]
    res = score("康拉德和石桥渡的纹章", docs)
    assert [r.id for r in res] == ["strong", "weak"]
    assert res[0].score > res[1].score


# ── small-corpus degeneration (new) ──────────────────────────────────

def test_single_doc_corpus_not_over_filtered():
    # n=1 -> df_cap floored at 2; the only doc's grams are never df-filtered.
    res = score("康拉德", [("only", "康拉德在此")])
    assert res and res[0].id == "only" and res[0].score == 3


def test_two_doc_corpus_no_crash_and_recalls():
    res = score("康拉德", [("a", "康拉德来了"), ("b", "无关内容而已")])
    assert [r.id for r in res] == ["a"]


def test_three_doc_shared_name_still_recalls():
    # df_cap stays 2 for n<=8; a name in 2 of 3 docs (df=2<=2) is still rare.
    docs = [("a", "康拉德说话"), ("b", "康拉德离开"), ("c", "完全无关的内容")]
    res = score("康拉德", docs)
    assert {r.id for r in res} == {"a", "b"}
