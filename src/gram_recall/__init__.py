"""gram-recall — zero-embedding rare-gram keyword recall for CJK text.

Public API:
    grams(text)                      -> candidate 2/3-char grams (set)
    score(query, docs)               -> single-pool rare-gram ranking
    recall(query, docs, top_k=5)     -> top-k results with excerpts
    excerpt(text, query)             -> window of text around the first match

    Config, ScoredDoc                -> tuning knobs and the result type
    DEFAULT_CONFIG, DEFAULT_STOP_GRAMS, DEFAULT_CJK_RUN
"""
from __future__ import annotations

from .algorithm import (
    DEFAULT_CJK_RUN,
    DEFAULT_CONFIG,
    DEFAULT_STOP_GRAMS,
    Config,
    ScoredDoc,
    excerpt,
    grams,
    recall,
    score,
)

__version__ = "0.1.0"

__all__ = [
    "grams",
    "score",
    "recall",
    "excerpt",
    "Config",
    "ScoredDoc",
    "DEFAULT_CONFIG",
    "DEFAULT_STOP_GRAMS",
    "DEFAULT_CJK_RUN",
    "__version__",
]
