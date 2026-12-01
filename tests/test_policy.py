from __future__ import annotations

import pytest

from panel.models import (
    Attempt,
    Failure,
    FailureKind,
    Issue,
    SectionRecord,
    Subtask,
    Verdict,
)
from panel.policy import Escalate, Retry, feedback_for, next_action

SUBTASK = Subtask(id="s", title="S", query="q", key_points=["p"])


def record(*kinds: FailureKind, verdict: Verdict | None = None) -> SectionRecord:
    attempts = [
        Attempt(number=i, failure=Failure(kind=k, detail=f"{k} detail"), verdict=verdict)
        for i, k in enumerate(kinds, start=1)
    ]
    return SectionRecord(subtask=SUBTASK, attempts=attempts)


@pytest.mark.parametrize(
    "kind", [FailureKind.TIMEOUT, FailureKind.PROVIDER_ERROR, FailureKind.MALFORMED_OUTPUT]
)
def test_transient_failures_retry_within_budget(kind: FailureKind) -> None:
    assert isinstance(next_action(record(kind), max_attempts=3), Retry)


@pytest.mark.parametrize("kind", [FailureKind.NO_EVIDENCE, FailureKind.REFUSED])
def test_permanent_failures_escalate_on_first_occurrence(kind: FailureKind) -> None:
    action = next_action(record(kind), max_attempts=3)
    assert isinstance(action, Escalate)
    assert action.reason.startswith(kind.value)


def test_budget_exhausted_escalates_with_the_last_failure() -> None:
    action = next_action(
        record(FailureKind.TIMEOUT, FailureKind.TIMEOUT, FailureKind.REJECTED), max_attempts=3
    )
    assert isinstance(action, Escalate)
    assert "3 attempts" in action.reason
    assert "rejected" in action.reason


def test_no_failure_is_a_programming_error() -> None:
    with pytest.raises(ValueError, match="no failed attempt"):
        next_action(SectionRecord(subtask=SUBTASK, attempts=[Attempt(number=1)]), 3)


def test_rejection_feedback_carries_the_judge_notes() -> None:
    verdict = Verdict(
        passed=False,
        issues=[Issue(criterion="supported", detail="sentence 2 is not in passage 1")],
        feedback="Remove the second sentence.",
    )
    action = next_action(record(FailureKind.REJECTED, verdict=verdict), max_attempts=3)
    assert isinstance(action, Retry)
    assert action.feedback is not None
    assert "Remove the second sentence." in action.feedback
    assert "supported: sentence 2 is not in passage 1" in action.feedback


def test_feedback_by_failure_kind() -> None:
    def fb(kind: FailureKind) -> str | None:
        return feedback_for(Attempt(number=1, failure=Failure(kind=kind, detail="x")))

    assert fb(FailureKind.MALFORMED_OUTPUT) is not None
    assert "JSON" in (fb(FailureKind.MALFORMED_OUTPUT) or "")
    assert "short" in (fb(FailureKind.TIMEOUT) or "")
    assert fb(FailureKind.PROVIDER_ERROR) is None  # resend unchanged
