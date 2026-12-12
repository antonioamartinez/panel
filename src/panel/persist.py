"""Checkpointed runs: resume a run after a crash, and inspect it round by round.

LangGraph saves the graph state after every superstep through a checkpointer. Here that is
LangGraph's own SQLite saver, so a run survives the process that started it and needs no
external service. A run is identified by its LangGraph `thread_id`, which panel calls the
run id.

The serializer gets an explicit allowlist of panel's own types. Without one, LangGraph
deserializes any class named in the checkpoint and logs that this will be blocked in a
future version; with a list that is too short, a record silently comes back as a plain dict.
A test round-trips a full run and fails on either.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import aiosqlite
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from pydantic import BaseModel

from panel import models
from panel.retrieval import models as retrieval_models

CHECKPOINT_TYPES: tuple[type, ...] = (
    models.Subtask,
    models.PlanOutput,
    models.DraftOutput,
    models.CriterionResult,
    models.JudgeOutput,
    models.FailureKind,
    models.Failure,
    models.Usage,
    models.Issue,
    models.Verdict,
    models.Attempt,
    models.SectionStatus,
    models.SectionRecord,
    models.RunStatus,
    models.SectionSummary,
    models.RunReport,
    retrieval_models.Chunk,
)


def serializer() -> JsonPlusSerializer:
    return JsonPlusSerializer(allowed_msgpack_modules=CHECKPOINT_TYPES)


@asynccontextmanager
async def open_checkpointer(path: Path) -> AsyncIterator[AsyncSqliteSaver]:
    """A SQLite checkpointer on `path`, created if missing, closed on exit."""
    path.parent.mkdir(parents=True, exist_ok=True)
    async with aiosqlite.connect(path) as conn:
        yield AsyncSqliteSaver(conn, serde=serializer())


class SectionView(BaseModel):
    id: str
    status: models.SectionStatus
    attempts: int
    last_failure: models.FailureKind | None
    detail: str | None


class RoundView(BaseModel):
    """Every section as `decide` left it at the end of one round."""

    round: int
    sections: list[SectionView]
    retried: list[str]
    escalated: list[str]
    next: list[str]


class RunView(BaseModel):
    run_id: str
    finished: bool
    next: list[str]  # nodes LangGraph will run on resume; empty once the run finished
    rounds: list[RoundView]
    report: models.RunReport | None
