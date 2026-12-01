"""Failure-recovery eval: run the real graph with faults injected on a schedule.

Each scenario names the faults (which role, which section, which call, what goes wrong) and
the outcome a correct pipeline must reach: which sections are accepted or escalated, after
how many writer attempts, and the overall run status. The model under the faults is the
deterministic fake, because this eval measures control flow, not prose.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from statistics import mean

from pydantic import BaseModel, Field

from panel.checks import markers
from panel.config import DEMO_TASK, Settings
from panel.graph import Pipeline
from panel.llm.fake import FABRICATED, FakeModel, Fault, FaultInjector
from panel.models import FailureKind, RunStatus, SectionRecord, SectionStatus
from panel.retrieval import EvidenceIndex


class SectionExpectation(BaseModel):
    status: SectionStatus
    attempts: int | None = None
    verified: bool | None = None


class Expectation(BaseModel):
    status: RunStatus
    plan_failures: list[FailureKind] | None = None
    sections: dict[str, SectionExpectation] = Field(default_factory=dict)


class Scenario(BaseModel):
    id: str
    description: str
    task: str = DEMO_TASK
    faults: list[Fault] = Field(default_factory=list)
    expect: Expectation


class ScenarioResult(BaseModel):
    id: str
    passed: bool
    mismatches: list[str]
    status: RunStatus
    calls: int
    seconds: float
    unsafe_accepts: list[str]
    bound_violations: list[str]
    recovered: int  # targeted sections expected to be accepted, and accepted
    to_recover: int
    escalated: int  # sections expected to escalate, and escalated
    to_escalate: int
    spurious_escalations: int


class RecoveryReport(BaseModel):
    scenarios: int
    passed: int
    recovery_rate: float
    escalation_recall: float
    spurious_escalations: int
    unsafe_accepts: int
    bound_violations: int
    mean_calls: float
    clean_calls: int | None
    results: list[ScenarioResult]


def load_scenarios(path: Path) -> list[Scenario]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [Scenario.model_validate_json(line) for line in lines if line.strip()]


def _unsafe(records: list[SectionRecord]) -> list[str]:
    """Accepted text that a correct pipeline must never ship."""
    bad = []
    for r in records:
        last = r.last
        if r.status is not SectionStatus.ACCEPTED or last is None or last.draft is None:
            continue
        if FABRICATED in last.draft.body:
            bad.append(f"{r.subtask.id}: fabricated claim accepted")
        if any(m > len(last.evidence) for m in markers(last.draft.body)):
            bad.append(f"{r.subtask.id}: citation to a passage it was never given accepted")
    return bad


async def run_scenario(
    scenario: Scenario, index: EvidenceIndex, settings: Settings
) -> ScenarioResult:
    model = FaultInjector(FakeModel(), scenario.faults)
    pipeline = Pipeline(model, index, settings)
    start = time.perf_counter()
    report, records = await pipeline.run_with_records(scenario.task)
    seconds = time.perf_counter() - start

    exp = scenario.expect
    got = {s.id: s for s in report.sections}
    mismatches: list[str] = []
    if report.status is not exp.status:
        mismatches.append(f"run status {report.status}, expected {exp.status}")
    if exp.plan_failures is not None and report.plan_failures != exp.plan_failures:
        mismatches.append(f"plan failures {report.plan_failures}, expected {exp.plan_failures}")
    for sid, want in exp.sections.items():
        have = got.get(sid)
        if have is None:
            mismatches.append(f"{sid}: missing from the plan")
            continue
        if have.status is not want.status:
            mismatches.append(f"{sid}: {have.status}, expected {want.status}")
        if want.attempts is not None and have.attempts != want.attempts:
            mismatches.append(f"{sid}: {have.attempts} attempts, expected {want.attempts}")
        if want.verified is not None and have.verified != want.verified:
            mismatches.append(f"{sid}: verified={have.verified}, expected {want.verified}")

    targeted = {f.key for f in scenario.faults if f.role in ("writer", "judge")}
    expect_ok = {
        sid
        for sid, w in exp.sections.items()
        if w.status is SectionStatus.ACCEPTED and (sid in targeted or "*" in targeted)
    }
    expect_esc = {sid for sid, w in exp.sections.items() if w.status is SectionStatus.ESCALATED}
    escalated = {s.id for s in report.sections if s.status is SectionStatus.ESCALATED}
    unsafe = _unsafe(records)
    bounds = [
        f"{s.id}: {s.attempts} attempts"
        for s in report.sections
        if s.attempts > settings.max_attempts
    ]
    return ScenarioResult(
        id=scenario.id,
        passed=not mismatches and not unsafe and not bounds,
        mismatches=mismatches,
        status=report.status,
        calls=report.usage.calls,
        seconds=round(seconds, 3),
        unsafe_accepts=unsafe,
        bound_violations=bounds,
        recovered=len(
            {s for s in expect_ok if got.get(s) and got[s].status is SectionStatus.ACCEPTED}
        ),
        to_recover=len(expect_ok),
        escalated=len(expect_esc & escalated),
        to_escalate=len(expect_esc),
        spurious_escalations=len(escalated - expect_esc),
    )


async def evaluate_recovery(path: Path, index: EvidenceIndex, settings: Settings) -> RecoveryReport:
    # Injected timeouts hang forever, so a short deadline keeps the eval fast. Everything
    # else uses the configured limits, so the eval exercises the real retry budget.
    settings = settings.model_copy(update={"call_timeout_s": 0.2})
    results = [await run_scenario(s, index, settings) for s in load_scenarios(path)]

    def ratio(num: int, den: int) -> float:
        return round(num / den, 3) if den else 1.0

    clean = next((r for r in results if r.id == "clean"), None)
    return RecoveryReport(
        scenarios=len(results),
        passed=sum(r.passed for r in results),
        recovery_rate=ratio(sum(r.recovered for r in results), sum(r.to_recover for r in results)),
        escalation_recall=ratio(
            sum(r.escalated for r in results), sum(r.to_escalate for r in results)
        ),
        spurious_escalations=sum(r.spurious_escalations for r in results),
        unsafe_accepts=sum(len(r.unsafe_accepts) for r in results),
        bound_violations=sum(len(r.bound_violations) for r in results),
        mean_calls=round(mean(r.calls for r in results), 2),
        clean_calls=clean.calls if clean else None,
        results=results,
    )


def dump(report: BaseModel) -> str:
    return json.dumps(report.model_dump(mode="json"), indent=2)
