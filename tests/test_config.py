"""Config overrides: stop set, floor, df ratio, gram sizes, CJK pattern."""
from __future__ import annotations

import re
from dataclasses import replace

from gram_recall import Config, DEFAULT_CONFIG, grams, score


def test_custom_stop_grams_suppress_a_name():
    # Stop every gram of the name; note a trigram alone is not enough, since its
    # two surviving bigrams (2 + 2 = 4) would still clear the default floor.
    cfg = replace(DEFAULT_CONFIG, stop_grams=DEFAULT_CONFIG.stop_grams | {"康拉德", "康拉", "拉德"})
    assert "康拉德" not in grams("康拉德在此", config=cfg)
    assert score("康拉德", [("a", "康拉德在此")], config=cfg) == []


def test_lower_score_floor_admits_a_bigram():
    cfg = replace(DEFAULT_CONFIG, score_floor=2)
    res = score("木柴", [("a", "他去搬运木柴了")], config=cfg)
    assert res and res[0].score == 2


def test_custom_gram_sizes_bigrams_only():
    cfg = replace(DEFAULT_CONFIG, gram_sizes=(2,))
    g = grams("康拉德", config=cfg)
    assert g == {"康拉", "拉德"}  # no trigram generated


def test_custom_cjk_pattern_includes_kana():
    # Extend the run pattern to cover Hiragana/Katakana as well as ideographs.
    cfg = replace(DEFAULT_CONFIG, cjk_pattern=re.compile(r"[぀-ヿ一-鿿]{2,}"))
    assert grams("ひらがな", config=DEFAULT_CONFIG) == set()  # default: ideographs only
    assert "ひらが" in grams("ひらがな", config=cfg)


def test_higher_df_ratio_keeps_more_grams():
    # 康拉德 in 3 of 4 docs. Default df_cap=2 filters it; ratio 0.9 keeps it.
    docs = [("a", "康拉德一"), ("b", "康拉德二"), ("c", "康拉德三"), ("d", "无关内容")]
    assert score("康拉德", docs) == []
    cfg = replace(DEFAULT_CONFIG, df_ratio=0.9)
    res = score("康拉德", docs, config=cfg)
    assert {r.id for r in res} == {"a", "b", "c"}


def test_config_is_frozen():
    import dataclasses
    import pytest
    assert isinstance(DEFAULT_CONFIG, Config)
    with pytest.raises(dataclasses.FrozenInstanceError):
        DEFAULT_CONFIG.score_floor = 1  # type: ignore[misc]
