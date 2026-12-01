"""Evidence lookup for the workers.

The corpus loader, chunker and BM25 index are adapted from docqa, the companion retrieval
project. Here they only have to answer one question per worker: which passages support this
section, and is there enough evidence to write it at all?
"""

from __future__ import annotations

from pathlib import Path

from panel.retrieval.bm25 import BM25Retriever
from panel.retrieval.corpus import chunk_corpus, load_corpus
from panel.retrieval.models import Chunk, Document, ScoredChunk
from panel.retrieval.stats import TermStats

__all__ = ["Chunk", "Document", "EvidenceIndex", "ScoredChunk"]


class EvidenceIndex:
    def __init__(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks
        self._bm25 = BM25Retriever(chunks)
        self.stats = TermStats(chunks)

    @classmethod
    def from_directory(cls, directory: Path) -> EvidenceIndex:
        return cls(chunk_corpus(load_corpus(directory), max_words=120, overlap_words=0))

    def search(self, query: str, k: int) -> list[ScoredChunk]:
        return self._bm25.search(query, k)

    def evidence(self, query: str, k: int, min_coverage: float) -> list[Chunk]:
        """Top-k chunks for `query`, or nothing when the best one does not cover the query.

        Coverage is the IDF-weighted share of query terms present in the best chunk. A query
        about Kubernetes scores near zero against a corpus of Python PEPs even when BM25 still
        returns something, and an empty result lets the worker fail fast with `no_evidence`
        instead of asking a model to write around a gap.
        """
        hits = self.search(query, k)
        if not hits:
            return []
        best = max(self.stats.coverage(query, h.chunk.index_text) for h in hits)
        if best < min_coverage:
            return []
        return [h.chunk for h in hits]
