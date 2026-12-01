"""Typed records that flow through the graph.

Two kinds live here. *Wire* models (`PlanOutput`, `DraftOutput`, `JudgeOutput`) are what a
model must return; their JSON schema is sent to the provider and every reply is validated
against them. *State* models (`SectionRecord`, `Attempt`, `RunReport`) are what the pipeline
keeps about the work, including every failure, so a run can always explain itself.
"""

from __future__ import annotations

import re
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from panel.retrieval import Chunk

_SLUG_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")


# ---- wire models: what each role must return -----------------------------------------


class Subtask(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str = Field(description="Short kebab-case identifier, unique within the plan")
    title: str = Field(description="Section heading for the brief")
    query: str = Field(description="Search query used to find evidence in the corpus")
    key_points: list[str] = Field(description="One to four points the section must cover")

    @field_validator("id")
    @classmethod
    def _slug(cls, v: str) -> str:
        if not _SLUG_RE.match(v):
            raise ValueError(f"id must be kebab-case, got {v!r}")
        return v

    @field_validator("key_points")
    @classmethod
    def _points(cls, v: list[str]) -> list[str]:
        if not 1 <= len(v) <= 4:
            raise ValueError("a subtask needs between one and four key points")
        return v


class PlanOutput(BaseModel):
    title: str = Field(description="Title of the brief")
    subtasks: list[Subtask] = Field(description="Independent sections, written in parallel")

    @model_validator(mode="after")
    def _unique_ids(self) -> PlanOutput:
        ids = [s.id for s in self.subtasks]
        if len(set(ids)) != len(ids):
            raise ValueError(f"subtask ids must be unique, got {ids}")
        if not self.subtasks:
            raise ValueError("a plan needs at least one subtask")
        return self


class DraftOutput(BaseModel):
    body: str = Field(
        description="One paragraph of prose. Every sentence ends with [n] citation markers."
    )


Criterion = Literal["supported", "complete", "focused"]
RUBRIC: tuple[Criterion, ...] = ("supported", "complete", "focused")


class CriterionResult(BaseModel):
    criterion: Criterion
    passed: bool
    note: str = Field(description="One sentence; required when passed is false")


class JudgeOutput(BaseModel):
    results: list[CriterionResult]
    feedback: str = Field(description="What the writer should change, or empty if passing")

    @model_validator(mode="after")
    def _every_criterion_once(self) -> JudgeOutput:
        seen = sorted(r.criterion for r in self.results)
        if seen != sorted(RUBRIC):
            raise ValueError(f"judge must score each of {list(RUBRIC)} exactly once, got {seen}")
        return self


# ---- failures ------------------------------------------------------------------------


class FailureKind(StrEnum):
    TIMEOUT = "timeout"  # the call did not finish within its deadline
    PROVIDER_ERROR = "provider_error"  # network, auth, rate limit, 5xx after SDK retries
    MALFORMED_OUTPUT = "malformed_output"  # reply did not validate against the wire model
    REFUSED = "refused"  # the provider declined the request
    NO_EVIDENCE = "no_evidence"  # the corpus does not cover the subtask
    REJECTED = "rejected"  # the judge failed the draft


RETRYABLE = frozenset(
    {
        FailureKind.TIMEOUT,
        FailureKind.PROVIDER_ERROR,
        FailureKind.MALFORMED_OUTPUT,
        FailureKind.REJECTED,
    }
)


class Failure(BaseModel):
    model_config = ConfigDict(frozen=True)

    kind: FailureKind
    detail: str

    @property
    def retryable(self) -> bool:
        return self.kind in RETRYABLE


# ---- state ----------------------------------------------------------------------------


class Usage(BaseModel):
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            calls=self.calls + other.calls,
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
        )


class Issue(BaseModel):
    model_config = ConfigDict(frozen=True)

    criterion: str
    detail: str


class Verdict(BaseModel):
    passed: bool
    issues: list[Issue] = Field(default_factory=list)
    feedback: str = ""
    # False when the model judge was unavailable and only the deterministic checks ran.
    verified: bool = True
    judge_failure: Failure | None = None


class Attempt(BaseModel):
    number: int
    feedback: str | None = None  # what the writer was told to fix, if this is a retry
    evidence: list[Chunk] = Field(default_factory=list)
    draft: DraftOutput | None = None
    failure: Failure | None = None
    verdict: Verdict | None = None
    usage: Usage = Field(default_factory=Usage)


class SectionStatus(StrEnum):
    PENDING = "pending"
    DRAFTED = "drafted"  # waiting for the judge
    FAILED = "failed"  # the latest attempt failed; `decide` will retry or escalate
    ACCEPTED = "accepted"
    ESCALATED = "escalated"  # gave up; needs a person


TERMINAL = frozenset({SectionStatus.ACCEPTED, SectionStatus.ESCALATED})


class SectionRecord(BaseModel):
    subtask: Subtask
    status: SectionStatus = SectionStatus.PENDING
    attempts: list[Attempt] = Field(default_factory=list)
    escalation: str | None = None

    @property
    def last(self) -> Attempt | None:
        return self.attempts[-1] if self.attempts else None

    @property
    def verified(self) -> bool:
        last = self.last
        return bool(last and last.verdict and last.verdict.verified)


class RunStatus(StrEnum):
    COMPLETE = "complete"  # every section accepted and verified by the judge
    PARTIAL = "partial"  # something was escalated or accepted without the model judge
    FAILED = "failed"  # no plan, or nothing was accepted


class SectionSummary(BaseModel):
    id: str
    title: str
    status: SectionStatus
    verified: bool
    attempts: int
    failures: list[FailureKind]
    escalation: str | None


class RunReport(BaseModel):
    status: RunStatus
    title: str
    markdown: str
    rounds: int
    sections: list[SectionSummary]
    plan_failures: list[FailureKind]
    usage: Usage
    reason: str | None = None
