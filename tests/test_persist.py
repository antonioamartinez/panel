from __future__ import annotations

import asyncio
import logging
import signal
import sys
import time
from pathlib import Path

import pytest

from panel.cli import _rounds_text
from panel.config import DEMO_TASK, Settings
from panel.graph import ModelMismatchError, Pipeline, RunExistsError, RunNotFoundError
from panel.llm import FakeModel, Fault, FaultInjector, FaultKind, ModelCall, ModelReply
from panel.models import (
    Attempt,
    DraftOutput,
    FailureKind,
    RunStatus,
    SectionRecord,
    SectionStatus,
    Verdict,
)
from panel.persist import open_checkpointer
from panel.retrieval import EvidenceIndex
from panel.retrieval.models import Chunk
from tests.conftest import ROOT


class Recording(FakeModel):
    """Records every call; raises an unexpected error on chosen calls, like a process dying."""

    def __init__(self, crash_on: set[tuple[str, str, int]] | None = None) -> None:
        super().__init__()
        self.calls: list[tuple[str, str]] = []
        self.crash_on = crash_on or set()

    async def complete[T](self, call: ModelCall[T]) -> ModelReply[T]:  # type: ignore[type-var]
        self.calls.append((call.role, call.key))
        n = self.calls.count((call.role, call.key))
        if (call.role, call.key, n) in self.crash_on:
            raise RuntimeError("process killed")
        return await super().complete(call)  # type: ignore[type-var]


LAST = "dataclasses-use-annotations"


async def test_checkpoints_round_trip_with_panel_types(
    tmp_path: Path, index: EvidenceIndex, settings: Settings, caplog: pytest.LogCaptureFixture
) -> None:
    db = tmp_path / "runs.sqlite"
    async with open_checkpointer(db) as saver:
        await Pipeline(FakeModel(), index, settings, saver).run(DEMO_TASK, "r1")
    caplog.set_level(logging.WARNING)
    async with open_checkpointer(db) as saver:  # a new connection, as after a restart
        pipeline = Pipeline(FakeModel(), index, settings, saver)
        report, records = await pipeline.resume("r1")
        view = await pipeline.inspect("r1")
    # A type missing from the allowlist would come back as a dict, and LangGraph's serializer
    # logs a warning for any type it loads without being told to.
    assert report.status is RunStatus.COMPLETE
    assert view.finished
    assert [r for r in caplog.records if r.name.startswith("langgraph")] == []
    for record in records:
        assert isinstance(record, SectionRecord)
        attempt = record.attempts[0]
        assert isinstance(attempt, Attempt)
        assert isinstance(attempt.draft, DraftOutput)
        assert isinstance(attempt.verdict, Verdict)
        assert all(isinstance(c, Chunk) for c in attempt.evidence)


async def test_resume_after_a_crash_reruns_only_the_lost_work(
    tmp_path: Path, index: EvidenceIndex, settings: Settings
) -> None:
    db = tmp_path / "runs.sqlite"
    async with open_checkpointer(db) as saver:
        crashing = Recording(crash_on={("judge", LAST, 1)})
        with pytest.raises(RuntimeError, match="process killed"):
            await Pipeline(crashing, index, settings, saver).run(DEMO_TASK, "r1")

    async with open_checkpointer(db) as saver:
        pipeline = Pipeline(Recording(), index, settings, saver)
        view = await pipeline.inspect("r1")
        assert not view.finished
        assert view.next == ["judge"]
        assert _rounds_text(view).endswith("run unfinished; resume would run: judge")
        report, _ = await pipeline.resume("r1")

    # The plan, the four drafts and three verdicts were saved; only the lost verdict reruns.
    assert pipeline.model.calls == [("judge", LAST)]  # type: ignore[attr-defined]
    clean = await Pipeline(FakeModel(), index, settings).run(DEMO_TASK)
    assert report.status is RunStatus.COMPLETE
    assert report.markdown == clean.markdown
    assert report.sections == clean.sections


async def test_resume_keeps_the_attempt_budget(
    tmp_path: Path, index: EvidenceIndex, settings: Settings
) -> None:
    # The section times out in round 1, and the process dies during its retry in round 2.
    timeout_first = Fault(role="writer", key=LAST, calls=[1], kind=FaultKind.TIMEOUT)
    db = tmp_path / "runs.sqlite"
    async with open_checkpointer(db) as saver:
        # The injected timeout never reaches the inner model, so its first call is the retry.
        crashing = FaultInjector(Recording(crash_on={("writer", LAST, 1)}), [timeout_first])
        with pytest.raises(RuntimeError):
            await Pipeline(crashing, index, settings, saver).run(DEMO_TASK, "r1")

    async with open_checkpointer(db) as saver:
        pipeline = Pipeline(Recording(), index, settings, saver)
        report, records = await pipeline.resume("r1")
        view = await pipeline.inspect("r1")

    assert pipeline.model.calls == [("writer", LAST), ("judge", LAST)]  # type: ignore[attr-defined]
    assert report.status is RunStatus.COMPLETE
    assert report.rounds == 2
    last = records[-1]
    assert [a.failure.kind if a.failure else None for a in last.attempts] == [
        FailureKind.TIMEOUT,
        None,
    ]
    assert [r.round for r in view.rounds] == [1, 2]
    assert view.rounds[0].retried == [LAST]


async def test_inspect_shows_each_round(
    tmp_path: Path, index: EvidenceIndex, settings: Settings
) -> None:
    model = FaultInjector(
        FakeModel(),
        [
            Fault(role="writer", key="function-annotations", calls=[1], kind=FaultKind.TIMEOUT),
            Fault(role="writer", key=LAST, calls="always", kind=FaultKind.PROVIDER_ERROR),
        ],
    )
    async with open_checkpointer(tmp_path / "runs.sqlite") as saver:
        pipeline = Pipeline(model, index, settings, saver)
        report = await pipeline.run(DEMO_TASK, "r1")
        view = await pipeline.inspect("r1")

    assert view.finished
    assert view.report == report
    assert [r.round for r in view.rounds] == [1, 2, 3]
    first, second, third = view.rounds
    assert first.retried == ["function-annotations", LAST]
    by_id = {s.id: s for s in first.sections}
    assert by_id["function-annotations"].status is SectionStatus.FAILED
    assert by_id["function-annotations"].last_failure is FailureKind.TIMEOUT
    assert second.retried == [LAST]
    assert third.retried == []
    assert third.escalated == [LAST]
    assert third.next == ["assemble"]
    assert {s.id: s.attempts for s in third.sections}[LAST] == settings.max_attempts


async def test_resuming_a_finished_run_calls_no_model(
    tmp_path: Path, index: EvidenceIndex, settings: Settings
) -> None:
    db = tmp_path / "runs.sqlite"
    async with open_checkpointer(db) as saver:
        first = await Pipeline(FakeModel(), index, settings, saver).run(DEMO_TASK, "r1")
        model = Recording()
        again, _ = await Pipeline(model, index, settings, saver).resume("r1")
    assert again == first
    assert model.calls == []


async def test_run_ids_are_checked(
    tmp_path: Path, index: EvidenceIndex, settings: Settings
) -> None:
    async with open_checkpointer(tmp_path / "runs.sqlite") as saver:
        pipeline = Pipeline(FakeModel(), index, settings, saver)
        with pytest.raises(RunNotFoundError):
            await pipeline.resume("missing")
        with pytest.raises(RunNotFoundError):
            await pipeline.inspect("missing")
        with pytest.raises(ValueError, match="run_id"):
            await pipeline.run(DEMO_TASK)
        await pipeline.run(DEMO_TASK, "r1")
        with pytest.raises(RunExistsError):
            await pipeline.run(DEMO_TASK, "r1")
    with pytest.raises(ValueError, match="run_id"):
        await Pipeline(FakeModel(), index, settings).run(DEMO_TASK, "r1")


@pytest.mark.skipif(sys.platform == "win32", reason="needs SIGKILL")
async def test_resume_after_the_process_is_killed(
    tmp_path: Path, index: EvidenceIndex, settings: Settings
) -> None:
    db, marker = tmp_path / "runs.sqlite", tmp_path / "hanging"
    proc = await asyncio.create_subprocess_exec(
        sys.executable, str(ROOT / "tests" / "crash_run.py"), str(db), str(marker), cwd=ROOT
    )
    try:
        deadline = time.monotonic() + 60
        while not marker.exists():
            assert proc.returncode is None, "the run exited before the judge call hung"
            assert time.monotonic() < deadline, "the judge call never hung"
            await asyncio.sleep(0.05)
    finally:
        proc.send_signal(signal.SIGKILL)  # no cleanup, no exception unwinding
        await proc.wait()

    async with open_checkpointer(db) as saver:
        pipeline = Pipeline(Recording(), index, settings, saver)
        report, _ = await pipeline.resume("r1")

    # Only the judge call that was hanging runs again; everything else came from disk.
    assert pipeline.model.calls == [("judge", LAST)]  # type: ignore[attr-defined]
    assert report.status is RunStatus.COMPLETE


async def test_resume_refuses_a_different_model(
    tmp_path: Path, index: EvidenceIndex, settings: Settings
) -> None:
    db = tmp_path / "runs.sqlite"
    async with open_checkpointer(db) as saver:
        crashing = Recording(crash_on={("judge", LAST, 1)})
        with pytest.raises(RuntimeError):
            await Pipeline(crashing, index, settings, saver).run(DEMO_TASK, "r1")
        claude = settings.model_copy(update={"provider": "anthropic"})
        model = Recording()
        with pytest.raises(ModelMismatchError, match="started with fake"):
            await Pipeline(model, index, claude, saver).resume("r1")
        assert model.calls == []
        report, _ = await Pipeline(model, index, settings, saver).resume("r1")
    assert report.status is RunStatus.COMPLETE
