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

import json
import sqlite3
import weakref
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import aiosqlite
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from pydantic import BaseModel

from panel import models

# The types that sit directly in the graph state, plus the enums inside them. Nested models
# such as Attempt or Verdict are rebuilt and validated by the record that holds them, so they
# need no entry. A test round-trips a run that stores every one of them.
CHECKPOINT_TYPES: tuple[type, ...] = (
    models.SectionRecord,
    models.SectionStatus,
    models.Failure,
    models.FailureKind,
    models.Usage,
    models.RunReport,
    models.RunStatus,
)


def serializer() -> JsonPlusSerializer:
    return JsonPlusSerializer(allowed_msgpack_modules=CHECKPOINT_TYPES)


@asynccontextmanager
async def open_checkpointer(path: Path) -> AsyncIterator[AsyncSqliteSaver]:
    """A SQLite checkpointer on `path`, created if missing, closed on exit."""
    path.parent.mkdir(parents=True, exist_ok=True)
    async with aiosqlite.connect(path) as conn:
        yield AsyncSqliteSaver(conn, serde=serializer())


# Run ids claimed in savers other than SQLite, such as the in-memory one tests use.
_claimed: weakref.WeakKeyDictionary[BaseCheckpointSaver[str], set[str]] = (
    weakref.WeakKeyDictionary()
)


async def claim_run(saver: BaseCheckpointSaver[str], run_id: str) -> bool:
    """Reserve `run_id` for a new run. False if another run already holds it.

    Two runs started on the same id at the same moment can both find no checkpoint before
    either writes one, and their rounds would then mix in one history. The claim is a single
    insert under a primary key, so SQLite lets exactly one of them through, across processes.
    """
    if isinstance(saver, AsyncSqliteSaver):
        async with saver.lock:
            conn = saver.conn
            await conn.execute("CREATE TABLE IF NOT EXISTS panel_runs (run_id TEXT PRIMARY KEY)")
            try:
                await conn.execute("INSERT INTO panel_runs (run_id) VALUES (?)", (run_id,))
            except sqlite3.IntegrityError:
                await conn.rollback()
                return False
            await conn.commit()
        return True
    # Without an await between the check and the add, no other task can claim in between.
    claimed = _claimed.setdefault(saver, set())
    if run_id in claimed:
        return False
    claimed.add(run_id)
    return True


async def release_run(saver: BaseCheckpointSaver[str], run_id: str) -> None:
    """Give back a claim, for a run that failed before it saved any checkpoint."""
    if isinstance(saver, AsyncSqliteSaver):
        async with saver.lock:
            await saver.conn.execute("DELETE FROM panel_runs WHERE run_id = ?", (run_id,))
            await saver.conn.commit()
    else:
        _claimed.get(saver, set()).discard(run_id)


async def saved_settings(saver: BaseCheckpointSaver[str], run_id: str) -> dict[str, Any] | None:
    """The settings a run started with, or None for a missing run or one saved before
    panel stored them."""
    found = await saver.aget_tuple({"configurable": {"thread_id": run_id}})
    return settings_from(found.metadata) if found is not None else None


def settings_from(metadata: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """The run's settings from a checkpoint's metadata, if it holds them."""
    value = metadata.get("panel_settings") if metadata else None
    if not isinstance(value, str):
        return None
    settings = json.loads(value)
    return settings if isinstance(settings, dict) else None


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
