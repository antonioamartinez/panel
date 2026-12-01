"""Okapi BM25 over an in-memory inverted index.

Lexical retrieval is the strong baseline for technical documentation: questions tend to
reuse exact identifiers (`__exit__`, `default_factory`) that a dense model may blur.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Sequence

from panel.retrieval.models import Chunk, ScoredChunk
from panel.text import tokenize


class BM25Retriever:
    name = "bm25"

    def __init__(self, chunks: Sequence[Chunk], *, k1: float = 1.5, b: float = 0.75) -> None:
        if not chunks:
            raise ValueError("BM25Retriever needs at least one chunk")
        self._chunks = list(chunks)
        self.k1 = k1
        self.b = b
        self._postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self._lengths: list[int] = []
        for idx, chunk in enumerate(self._chunks):
            counts = Counter(tokenize(chunk.index_text))
            self._lengths.append(sum(counts.values()))
            for term, tf in counts.items():
                self._postings[term].append((idx, tf))
        n = len(self._chunks)
        self._avg_len = sum(self._lengths) / n
        self.idf: dict[str, float] = {
            term: math.log(1 + (n - len(p) + 0.5) / (len(p) + 0.5))
            for term, p in self._postings.items()
        }
        self._max_idf = math.log(1 + (n + 0.5) / 0.5)

    @property
    def chunks(self) -> Sequence[Chunk]:
        return self._chunks

    def term_idf(self, term: str) -> float:
        """IDF for a normalized term; unseen terms get the maximum (they are maximally rare)."""
        return self.idf.get(term, self._max_idf)

    def search(self, query: str, k: int) -> list[ScoredChunk]:
        scores: dict[int, float] = defaultdict(float)
        for term in set(tokenize(query)):
            postings = self._postings.get(term)
            if not postings:
                continue
            idf = self.idf[term]
            for idx, tf in postings:
                norm = self.k1 * (1 - self.b + self.b * self._lengths[idx] / self._avg_len)
                scores[idx] += idf * tf * (self.k1 + 1) / (tf + norm)
        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:k]
        return [ScoredChunk(chunk=self._chunks[i], score=s) for i, s in ranked]
