"""Zero-embedding, rare-gram keyword recall for CJK text.

The problem this solves: retrieving the few relevant items from a long history
(chat turns, event logs, notes) *without* embeddings. In production this path is
the main one — a real corpus of 77k events had only 0.65% vector coverage
(region-locked platform embedders, almost nobody configures a BYOK embedder), so
the semantic path is effectively dead for most users and a deterministic keyword
fallback carries the load.

Chinese has no word boundaries, so the algorithm slides a 2/3-character window
over each run of CJK ideographs to produce candidate grams (no tokenizer
dependency). Common grams are suppressed two ways: a query-side stop set of
high-frequency function words, and a corpus-side document-frequency filter (a
gram appearing in more than ~25% of documents carries no discriminating signal).
A score floor enforces *precision over recall*: a single two-character gram is
never enough to recall (too weak), a single three-character gram (a typical name
length) is. Below the floor the recall set is empty — the design would rather
return nothing than inject a false memory.

Public API
    grams(text)                     -> set[str]          candidate grams
    score(query, docs)              -> list[ScoredDoc]   single-pool ranking
    recall(query, docs, top_k=5)    -> list[ScoredDoc]   top-k, with excerpts
    excerpt(text, query)            -> str               window around a match

All behavior is tunable through a `Config`; module-level defaults are exposed as
`DEFAULT_CONFIG`, `DEFAULT_STOP_GRAMS`, and `DEFAULT_CJK_RUN`.

Extracted from the RPG Roleplay platform's episodic-recall subsystem.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from typing import Any, Sequence, Union

# A run of two or more CJK unified ideographs (U+4E00–U+9FFF). Latin letters,
# digits, punctuation, emoji, and kana all break a run, so a gram never spans a
# non-CJK boundary. This deliberately covers only the base ideograph block; to
# include CJK Extension A/B, kana, or Hangul, pass a custom `cjk_pattern`.
DEFAULT_CJK_RUN = re.compile(r"[一-鿿]{2,}")

# Query-side stop grams: high-frequency Chinese function words and narrative
# filler. They appear in almost any corpus and carry no situational signal, so
# they are dropped before scoring. Corpus-side frequency is handled separately by
# the document-frequency filter in `score`; this set only blocks the query side.
DEFAULT_STOP_GRAMS: frozenset[str] = frozenset((
    "一个", "什么", "没有", "知道", "现在", "已经", "自己", "他们", "我们", "你们",
    "这个", "那个", "时候", "可以", "不是", "就是", "但是", "然后", "开始", "继续",
    "出现", "看到", "听到", "感到", "觉得", "地方", "东西", "事情", "这里", "那里",
    "怎么", "为什", "么样", "一下", "一起", "之前", "之后", "还是", "或者", "如果",
    "告诉", "打算", "准备", "想起", "回想",
))


@dataclass(frozen=True)
class Config:
    """Tunable thresholds for the recall algorithm.

    stop_grams:    query-side grams to drop before scoring.
    gram_sizes:    sliding-window sizes, in the order grams are generated.
    score_floor:   minimum per-document score to be recalled. With the default
                   3, a lone two-character gram (score 2) never recalls but a
                   lone three-character gram (score 3) does — precision over
                   recall.
    df_ratio:      a gram present in more than `df_ratio` of the corpus is
                   treated as too common and ignored (poor-man's IDF).
    df_cap_floor:  lower bound on the document-frequency cap, so tiny corpora are
                   not over-filtered (with the default 2, nothing is df-filtered
                   in a corpus of 2 or fewer documents).
    cjk_pattern:   compiled regex matching a run of gram-eligible characters.
    excerpt_window: characters of context kept on each side of an excerpt match.
    """

    stop_grams: frozenset[str] = DEFAULT_STOP_GRAMS
    gram_sizes: tuple[int, ...] = (2, 3)
    score_floor: int = 3
    df_ratio: float = 0.25
    df_cap_floor: int = 2
    cjk_pattern: "re.Pattern[str]" = field(default=DEFAULT_CJK_RUN)
    excerpt_window: int = 120


DEFAULT_CONFIG = Config()


@dataclass(frozen=True)
class ScoredDoc:
    """A document that passed the score floor.

    id:            the caller-supplied identifier, or the positional index if the
                   document was provided as a bare string.
    text:          the document text that was searched.
    score:         sum of the lengths of the distinct matched grams (see `score`).
    matched_grams: the grams that contributed to the score, longest first. Grams
                   nested inside a longer matched gram are excluded.
    excerpt:       a window of text around the first match, or None. Populated by
                   `recall(..., with_excerpt=True)`; None after a bare `score`.
    """

    id: Any
    text: str
    score: int
    matched_grams: tuple[str, ...] = ()
    excerpt: Union[str, None] = None


# A document is either a bare string (its id becomes its position) or an
# (id, text) pair carrying any hashable/unhashable id the caller wants back.
Doc = Union[str, "tuple[Any, str]"]


def grams(text: str, *, config: Config = DEFAULT_CONFIG) -> set[str]:
    """Extract candidate grams from `text`.

    Slides each configured window size over every run of CJK characters and drops
    any gram in the stop set. Non-CJK characters split runs, so no gram spans a
    latin/punctuation/emoji boundary. Returns an unordered set (callers that need
    determinism should sort it themselves).
    """
    out: set[str] = set()
    for run in config.cjk_pattern.findall(text or ""):
        for n in config.gram_sizes:
            for i in range(len(run) - n + 1):
                g = run[i:i + n]
                if g not in config.stop_grams:
                    out.add(g)
    return out


def _normalize_docs(docs: Sequence[Doc]) -> list[tuple[Any, str]]:
    """Coerce the accepted document shapes to a list of (id, text) pairs.

    A bare string gets its positional index as its id; a two-tuple is taken as
    (id, text) with the text coerced to `str`. Anything else raises TypeError.
    """
    out: list[tuple[Any, str]] = []
    for i, d in enumerate(docs):
        if isinstance(d, str):
            out.append((i, d))
        elif isinstance(d, tuple) and len(d) == 2:
            out.append((d[0], str(d[1])))
        else:
            raise TypeError(
                "each doc must be a str or an (id, text) 2-tuple, "
                f"got {type(d).__name__} at index {i}"
            )
    return out


def _sort_grams(gs: "Sequence[str] | set[str]") -> list[str]:
    """Longest first, then lexicographic — a total, process-stable order.

    A plain `key=len` sort leaves same-length grams in set-iteration order, which
    is randomized per process (string hash seeding). The lexicographic tiebreak
    makes gram ordering — and therefore excerpt anchoring and `matched_grams` —
    deterministic across runs.
    """
    return sorted(gs, key=lambda g: (-len(g), g))


def _dedup_nested(hit_grams: Sequence[str]) -> list[str]:
    """Drop any gram that is a substring of an already-kept longer gram.

    Processing longest first, a gram is kept unless it is contained in one
    already kept. So a matched three-gram absorbs its own two-gram substrings
    (they are not scored again), but two overlapping three-grams that are not
    substrings of each other both count. The kept *set* is independent of input
    order; `_sort_grams` only fixes the returned order.
    """
    kept: list[str] = []
    for g in hit_grams:
        if not any(g in k for k in kept):
            kept.append(g)
    return kept


def score(query: str, docs: Sequence[Doc], *, config: Config = DEFAULT_CONFIG) -> list[ScoredDoc]:
    """Rank `docs` against `query` by rare-gram overlap in a single pool.

    Grams from the query that survive the corpus document-frequency filter are
    the recall signal. Each document scores the summed length of its distinct
    matched grams (nested grams counted once); documents below `score_floor` are
    dropped. Results are sorted by score descending, ties broken by input order
    (earlier documents rank first) — pass your most-preferred documents first.

    Merging every candidate source into one pool and ranking once is deliberate:
    scoring pools separately and short-circuiting on the first non-empty one lets
    a weakly-relevant item from a privileged source outrank a strong match from
    another. One pool, one ranking — provenance is not priority.

    Returns an empty list when the query yields no grams, no document survives the
    frequency filter, or nothing clears the floor. Empty means "inject nothing".
    """
    qgrams = grams(query, config=config)
    items = _normalize_docs(docs)
    if not qgrams or not items:
        return []
    texts = [t for _, t in items]
    n = len(texts)
    df_cap = max(config.df_cap_floor, int(n * config.df_ratio))
    rare: set[str] = set()
    for g in qgrams:
        df = sum(1 for t in texts if g in t)
        if 0 < df <= df_cap:
            rare.add(g)
    if not rare:
        return []
    scored: list[tuple[int, int, Any, str, tuple[str, ...]]] = []
    for pos, (doc_id, text) in enumerate(items):
        hit = _sort_grams([g for g in rare if g in text])
        if not hit:
            continue
        kept = _dedup_nested(hit)
        s = sum(len(g) for g in kept)
        if s >= config.score_floor:
            scored.append((s, pos, doc_id, text, tuple(kept)))
    scored.sort(key=lambda t: (-t[0], t[1]))
    return [ScoredDoc(id=did, text=txt, score=s, matched_grams=kg)
            for s, _pos, did, txt, kg in scored]


def excerpt(text: str, query: str, *, window: "int | None" = None,
            config: Config = DEFAULT_CONFIG) -> str:
    """Return a window of `text` centred on its first query-gram match.

    Prefers the longest query gram; ties are broken lexicographically so the
    anchor is deterministic. The window is `window` characters on each side
    (defaulting to `config.excerpt_window`), with an ellipsis marking a trimmed
    side. If no gram matches — e.g. a non-CJK query — falls back to the leading
    `2 * window` characters.
    """
    w = config.excerpt_window if window is None else window
    pos = -1
    for g in _sort_grams(grams(query, config=config)):
        pos = text.find(g)
        if pos >= 0:
            break
    if pos < 0:
        return text[: w * 2]
    lo = max(0, pos - w)
    hi = min(len(text), pos + w)
    prefix = "…" if lo > 0 else ""
    suffix = "…" if hi < len(text) else ""
    return prefix + text[lo:hi] + suffix


def recall(query: str, docs: Sequence[Doc], *, top_k: int = 5,
           with_excerpt: bool = True, config: Config = DEFAULT_CONFIG) -> list[ScoredDoc]:
    """Score `docs` and return the top `top_k`, optionally with excerpts.

    Thin wrapper over `score`: takes the highest-scoring `top_k` results and,
    when `with_excerpt` is true, fills each `ScoredDoc.excerpt`. `top_k <= 0`
    returns an empty list. An empty ranking stays empty (recall over-injects
    nothing).
    """
    ranked = score(query, docs, config=config)
    k = int(top_k)
    if k <= 0:
        return []
    ranked = ranked[:k]
    if not with_excerpt:
        return ranked
    return [replace(sd, excerpt=excerpt(sd.text, query, config=config)) for sd in ranked]
