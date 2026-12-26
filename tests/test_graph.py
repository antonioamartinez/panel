from __future__ import annotations

import asyncio
import logging

import pytest

from panel.config import DEMO_TASK, Settings
from panel.graph import Pipeline
from panel.llm import FakeModel, Fault, FaultInjector, FaultKind, ModelCall, ModelReply
from panel.models import FailureKind, PlanOutput, RunStatus, SectionStatus, Subtask
from panel.retrieval import EvidenceIndex


async def test_demo_brief_is_complete_and_cited(index: EvidenceIndex, settings: Settings) -> None:
    report = await Pipeline(FakeModel(), index, settings).run(DEMO_TASK)
    assert report.status is RunStatus.COMPLETE
    assert report.rounds == 1
    assert [s.status for s in report.sections] == [SectionStatus.ACCEPTED] * 4
    # one plan call, then one writer and one judge call per section
    assert report.usage.calls == 9
    assert report.markdown.startswith("# Brief for a team adopting type hints")
    assert "## Sources" in report.markdown
    assert "[1]" in report.markdown


class SlowModel(FakeModel):
    """Counts how many writer calls are in flight at once."""

    def __init__(self) -> None:
        self.active = 0
        self.peak = 0

    async def complete[T](self, call: ModelCall[T]) -> ModelReply[T]:  # type: ignore[type-var]
        if call.role != "writer":
            return await super().complete(call)  # type: ignore[type-var]
        self.active += 1
        self.peak = max(self.peak, self.active)
        await asyncio.sleep(0.02)
        self.active -= 1
        return await super().complete(call)  # type: ignore[type-var]


async def test_writers_run_in_parallel_up_to_the_limit(
    index: EvidenceIndex, settings: Settings
) -> None:
    model = SlowModel()
    await Pipeline(model, index, settings).run(DEMO_TASK)
    assert model.peak == 4

    model = SlowModel()
    limited = settings.model_copy(update={"max_concurrency": 2})
    await Pipeline(model, index, limited).run(DEMO_TASK)
    assert model.peak == 2


async def test_no_evidence_escalates_without_a_model_call(
    index: EvidenceIndex, settings: Settings
) -> None:
    report = await Pipeline(FakeModel(), index, settings).run(
        "Brief: what function annotations are for; kubernetes pod autoscaling"
    )
    assert report.status is RunStatus.PARTIAL
    k8s = report.sections[1]
    assert k8s.status is SectionStatus.ESCALATED
    assert k8s.failures == [FailureKind.NO_EVIDENCE]
    assert "## Open items" in report.markdown
    assert report.usage.calls == 3  # plan, one writer, one judge; nothing for kubernetes


class OverPlanner(FakeModel):
    async def complete[T](self, call: ModelCall[T]) -> ModelReply[T]:  # type: ignore[type-var]
        if call.role == "planner":
            subtasks = [
                Subtask(id=f"s{i}", title=f"S{i}", query="annotations", key_points=["a"])
                for i in range(9)
            ]
            return ModelReply(value=PlanOutput(title="t", subtasks=subtasks))  # type: ignore[arg-type]
        return await super().complete(call)  # type: ignore[type-var]


async def test_a_plan_over_the_section_limit_is_rejected(
    index: EvidenceIndex, settings: Settings
) -> None:
    report = await Pipeline(OverPlanner(), index, settings).run("anything")
    assert report.status is RunStatus.FAILED
    assert report.plan_failures == [FailureKind.MALFORMED_OUTPUT] * 2
    assert report.reason is not None
    assert "limit" in report.reason


async def test_judge_outage_ships_unverified_and_reports_partial(
    index: EvidenceIndex, settings: Settings
) -> None:
    model = FaultInjector(
        FakeModel(), [Fault(role="judge", calls="always", kind=FaultKind.PROVIDER_ERROR)]
    )
    report = await Pipeline(model, index, settings).run(DEMO_TASK)
    assert report.status is RunStatus.PARTIAL
    assert all(s.status is SectionStatus.ACCEPTED and not s.verified for s in report.sections)
    assert "Not reviewed by the model judge" in report.markdown


async def test_every_section_failing_fails_the_run(
    index: EvidenceIndex, settings: Settings
) -> None:
    model = FaultInjector(
        FakeModel(), [Fault(role="writer", calls="always", kind=FaultKind.REFUSAL)]
    )
    report = await Pipeline(model, index, settings).run(DEMO_TASK)
    assert report.status is RunStatus.FAILED
    assert all(s.status is SectionStatus.ESCALATED for s in report.sections)


@pytest.mark.parametrize("max_attempts", [1, 2, 5])
async def test_attempt_budget_is_respected_and_terminates(
    index: EvidenceIndex, settings: Settings, max_attempts: int
) -> None:
    model = FaultInjector(
        FakeModel(), [Fault(role="writer", calls="always", kind=FaultKind.TIMEOUT)]
    )
    tight = settings.model_copy(update={"max_attempts": max_attempts, "call_timeout_s": 0.01})
    report = await Pipeline(model, index, tight).run(DEMO_TASK)
    assert all(s.attempts == max_attempts for s in report.sections)
    assert report.rounds == max_attempts


async def test_retry_feedback_reaches_the_writer(index: EvidenceIndex, settings: Settings) -> None:
    model = FaultInjector(
        FakeModel(),
        [Fault(role="writer", key="function-annotations", calls=[1], kind=FaultKind.MALFORMED)],
    )
    pipeline = Pipeline(model, index, settings)
    _, records = await pipeline.run_with_records(DEMO_TASK)
    first, second = records[0].attempts
    assert first.failure is not None
    assert first.failure.kind is FailureKind.MALFORMED_OUTPUT
    assert second.feedback is not None
    assert "invalid" in second.feedback


async def test_each_model_call_is_logged_with_its_outcome(
    index: EvidenceIndex, settings: Settings, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="panel")
    model = FaultInjector(
        FakeModel(),
        [Fault(role="writer", key="function-annotations", calls=[1], kind=FaultKind.TIMEOUT)],
    )
    report = await Pipeline(model, index, settings).run(DEMO_TASK)
    lines = [r.getMessage() for r in caplog.records if r.name == "panel.graph"]
    assert len(lines) == report.usage.calls
    assert sum("outcome=timeout" in line for line in lines) == 1
    assert any("role=writer key=function-annotations outcome=timeout" in line for line in lines)
    assert any(line.startswith("model_call role=planner key=plan outcome=ok") for line in lines)
