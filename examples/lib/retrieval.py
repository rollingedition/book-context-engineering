"""Retrieval over the tariff clauses: the keyword filter (chapter 1's v0) and BM25 (chapter 5).

Keyword filter. A clause is matched when one of its title's content words is a content word of the question. Content
words are the letters and digits of the text, lower-cased, without English stopwords (STOPWORDS) and without the
tariff vocabulary in TARIFF_STOP. TARIFF_STOP is every title word that occurs in more than 10% of the distinct clause
titles (160 clauses; each clause's two versions share one title). It is written out here, so it cannot change
silently; `derive_tariff_stop` reproduces it from the data, and a test checks the two agree. The filter is kept
rough on purpose: it is not tuned to make answers right.

BM25. `ClauseIndex` ranks clauses with bm25s 0.3.17 over each clause's title and text. Its tokens are the letters
and digits of two or more characters, lower-cased, without STOPWORDS; no stemming. Clauses with no shared token are
not returned. Ties sort by (score descending, clause ID ascending, version), so the order never depends on the
index's internal order or on hash seeds.
"""
from __future__ import annotations

import re
from collections import Counter

import bm25s

# Function words that carry no subject. Both sides of the keyword filter, and BM25's tokens, drop them.
STOPWORDS = frozenset(
    "a an and are as at be been by can do does for from give has have how i if in is it its me my of on or our should "
    "so tell that the their them there this to was we what when where which who why will with would you your there's"
    .split()
)

# Title words in more than 10% of the 160 distinct clause titles (derive_tariff_stop). Literal on purpose: a change
# here changes what the keyword filter matches, so it is a recorded decision, not a re-derivation.
TARIFF_STOP = frozenset(
    "assistance day delay fee line mardell needed night quennel refund sallow services standard ticket tollmere "
    "wrenhill".split()
)

THRESHOLD = 0.10


def _id_key(clause_id: str) -> tuple[int, ...]:
    return tuple(int(x) for x in clause_id.split("."))


def _letters_and_digits(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def content_words(text: str) -> set[str]:
    """The keyword filter's words: no English stopwords, no tariff vocabulary."""
    return {w for w in _letters_and_digits(text) if w not in STOPWORDS and w not in TARIFF_STOP}


def bm25_tokens(text: str) -> list[str]:
    """BM25's tokens: two or more characters, no English stopwords, no stemming."""
    return [w for w in _letters_and_digits(text) if len(w) > 1 and w not in STOPWORDS]


def derive_tariff_stop(clauses: list[dict]) -> frozenset[str]:
    """The title words that occur in more than THRESHOLD of the distinct clause IDs' titles, English stopwords aside."""
    titles = {}
    for c in clauses:
        titles.setdefault(c["id"], c["subject"])
    counts = Counter()
    for title in titles.values():
        counts.update({w for w in _letters_and_digits(title) if w not in STOPWORDS})
    return frozenset(w for w, n in counts.items() if n > THRESHOLD * len(titles))


def keyword_filter(question: str, clauses: list[dict]) -> list[dict]:
    """The clauses whose title shares a content word with the question, kept in clause-ID order (both versions)."""
    asked = content_words(question)
    return [c for c in clauses if asked & content_words(c["subject"])]


class ClauseIndex:
    """BM25 over clause rows (each with id, version, subject and text). Build once; rank per question."""

    def __init__(self, clauses: list[dict]):
        self.clauses = sorted(clauses, key=lambda c: (_id_key(c["id"]), c["version"]))
        corpus = [bm25_tokens(c["subject"] + " " + c["text"]) for c in self.clauses]
        self._bm25 = bm25s.BM25()
        self._bm25.index(corpus, show_progress=False)

    def ranked(self, question: str) -> list[tuple[dict, float]]:
        """Every clause with a score above zero, best first: score descending, then clause ID, then version."""
        query = bm25_tokens(question)
        if not query:
            return []
        scores = self._bm25.get_scores(query)
        hits = [(i, round(float(s), 9)) for i, s in enumerate(scores) if s > 0]
        hits.sort(key=lambda h: (-h[1], _id_key(self.clauses[h[0]]["id"]), self.clauses[h[0]]["version"]))
        return [(self.clauses[i], s) for i, s in hits]

    def top_k(self, question: str, k: int) -> list[dict]:
        """The k best clauses (fewer if fewer score above zero), in rank order."""
        return [c for c, _ in self.ranked(question)[:k]]


def top_k_picker(index: ClauseIndex, k: int):
    """A `pick(question, clauses)` for context.build: the index's top k. The clauses argument is ignored."""
    def pick(question: str, clauses: list[dict]) -> list[dict]:
        return index.top_k(question, k)
    return pick


