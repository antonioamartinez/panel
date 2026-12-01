"""Small, dependency-free text utilities shared by indexing, retrieval and answering."""

from __future__ import annotations

import re

_TOKEN_RE = re.compile(r"[a-z0-9_]+")
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9`\"'(\[])")

_STOPWORD_TEXT = """
a an and are as at be been but by can could did do does doing for from had has have
how i if in into is it its may me might must my of on or our should so such than that
the their them then there these they this those to too was we were what when where which
while who whom why will with would you your about after again all also any because before
between both each few further here just more most no nor not now only other own same some
very s t
"""
STOPWORDS: frozenset[str] = frozenset(_STOPWORD_TEXT.split())


def _normalize(token: str) -> str:
    """Strip a plural 's' so 'docstrings' matches 'docstring'. Deliberately conservative."""
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def tokenize(text: str, *, keep_stopwords: bool = False) -> list[str]:
    """Lowercase, split on non-word characters, drop stopwords, and normalize plurals."""
    tokens = _TOKEN_RE.findall(text.lower())
    if not keep_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS]
    return [_normalize(t) for t in tokens]


_ENUMERATOR_END_RE = re.compile(r"(^|\s)\d{1,2}\.$")
_BARE_ENUMERATOR_RE = re.compile(r"^\d{1,2}\.$")


def split_sentences(text: str) -> list[str]:
    """Split prose into sentences. Good enough for English technical documentation.

    A fragment that ends in a list enumerator ("...order: 1.") is joined to the next one,
    so an inline numbered list stays a single sentence instead of shattering.
    """
    flat = " ".join(text.split())
    if not flat:
        return []
    out: list[str] = []
    for piece in (p.strip() for p in _SENTENCE_RE.split(flat)):
        if not piece:
            continue
        if out and (_ENUMERATOR_END_RE.search(out[-1]) or _BARE_ENUMERATOR_RE.match(piece)):
            out[-1] = f"{out[-1]} {piece}"
        else:
            out.append(piece)
    return out


def word_count(text: str) -> int:
    return len(text.split())
