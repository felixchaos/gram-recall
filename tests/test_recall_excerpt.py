"""top-k recall and excerpt windowing.

The excerpt anchor test is ported from the source platform's
`test_excerpt_windows_long_message`.
"""
from __future__ import annotations

from gram_recall import excerpt, recall


def test_recall_limits_to_top_k():
    docs = [
        ("a", "康拉德在石桥渡提起纹章的来历"),   # highest
        ("b", "康拉德与石桥渡"),                 # mid
        ("c", "只提到康拉德一次"),               # lowest
    ]
    res = recall("康拉德 石桥渡 纹章", docs, top_k=2)
    assert len(res) == 2
    assert res[0].score >= res[1].score


def test_recall_top_k_zero_is_empty():
    assert recall("康拉德", [("a", "康拉德在此")], top_k=0) == []


def test_recall_fills_excerpt_by_default():
    res = recall("康拉德", [("a", "很久以前康拉德来过这里")])
    assert res and res[0].excerpt is not None
    assert "康拉德" in res[0].excerpt


def test_recall_without_excerpt_leaves_none():
    res = recall("康拉德", [("a", "康拉德在此")], with_excerpt=False)
    assert res and res[0].excerpt is None


def test_recall_below_floor_stays_empty():
    # A lone bigram never clears the floor -> nothing injected.
    assert recall("木柴", [("a", "他去搬运木柴了")]) == []


# ── excerpt windowing ────────────────────────────────────────────────

def test_excerpt_windows_long_message():
    long_text = "废话" * 200 + "菲奥娜收下了银怀表" + "废话" * 200
    ex = excerpt(long_text, "菲奥娜的银怀表")
    assert "菲奥娜" in ex
    assert len(ex) <= 250
    assert ex.startswith("…") and ex.endswith("…")


def test_excerpt_no_ellipsis_when_text_fits():
    ex = excerpt("康拉德就在这里", "康拉德")
    assert ex == "康拉德就在这里"
    assert not ex.startswith("…") and not ex.endswith("…")


def test_excerpt_falls_back_when_no_gram_matches():
    # A query with no CJK grams yields no anchor -> leading 2*window chars.
    text = "废话废话废话"
    assert excerpt(text, "abc def") == text


def test_excerpt_custom_window():
    text = "零" * 50 + "康拉德" + "零" * 50
    ex = excerpt(text, "康拉德", window=5)
    assert "康拉德" in ex and len(ex) <= 12  # 2*5 + up to 2 ellipses
