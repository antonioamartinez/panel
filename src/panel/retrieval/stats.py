"""Corpus term statistics used outside ranking: answerability checks and sentence scoring."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence

from panel.retrieval.models import Chunk
from panel.text import tokenize


class TermStats:
    def __init__(self, chunks: Sequence[Chunk]) -> None:
        df: Counter[str] = Counter()
        for chunk in chunks:
            df.update(set(tokenize(chunk.index_text)))
        self.n = len(chunks)
        self._idf = {t: math.log((1 + self.n) / (1 + c)) + 1.0 for t, c in df.items()}
        self._unseen = math.log(1 + self.n) + 1.0

    def idf(self, term: str) -> float:
        return self._idf.get(term, self._unseen)

    def coverage(self, query: str, text: str) -> float:
        """IDF-weighted share of the query's terms that appear in `text`, in [0, 1].

        Rare terms dominate, so "garbage collector cycles" scores low against a chunk that
        only shares the word "python", which is exactly the signal used to abstain.
        """
        q_terms = set(tokenize(query))
        if not q_terms:
            return 0.0
        t_terms = set(tokenize(text))
        total = sum(self.idf(t) for t in q_terms)
        found = sum(self.idf(t) for t in q_terms if t in t_terms)
        return found / total
