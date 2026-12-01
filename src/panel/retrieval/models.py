"""Corpus records. Frozen so a chunk can be shared between parallel workers safely."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class Document(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    title: str
    path: str
    text: str


class Chunk(BaseModel):
    """A retrievable unit. `index_text` adds the title and section so short chunks keep context."""

    model_config = ConfigDict(frozen=True)

    id: str
    doc_id: str
    title: str
    section: str
    text: str

    @property
    def index_text(self) -> str:
        return f"{self.title}. {self.section}. {self.text}"


class ScoredChunk(BaseModel):
    model_config = ConfigDict(frozen=True)

    chunk: Chunk
    score: float
