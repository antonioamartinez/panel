"""What to do with a section whose latest attempt failed. Pure functions, unit tested."""

from __future__ import annotations

from dataclasses import dataclass

from panel.models import Attempt, FailureKind, SectionRecord


@dataclass(frozen=True)
class Retry:
    feedback: str | None


@dataclass(frozen=True)
class Escalate:
    reason: str


def next_action(record: SectionRecord, max_attempts: int) -> Retry | Escalate:
    last = record.last
    if last is None or last.failure is None:
        raise ValueError(f"section {record.subtask.id} has no failed attempt to act on")
    failure = last.failure
    if not failure.retryable:
        # Retrying cannot change the outcome: the corpus will not grow and a refusal is a
        # decision, not a glitch. Escalate on the first occurrence and save the calls.
        return Escalate(f"{failure.kind}: {failure.detail}")
    if len(record.attempts) >= max_attempts:
        return Escalate(
            f"gave up after {len(record.attempts)} attempts; last failure was "
            f"{failure.kind}: {failure.detail}"
        )
    return Retry(feedback=feedback_for(last))


def feedback_for(attempt: Attempt) -> str | None:
    """What the writer should hear on its next try. None means: same request, no notes."""
    failure = attempt.failure
    assert failure is not None
    match failure.kind:
        case FailureKind.REJECTED:
            verdict = attempt.verdict
            if verdict is None:
                return failure.detail
            notes = "\n".join(f"- {i.criterion}: {i.detail}" for i in verdict.issues)
            return "\n".join(part for part in (verdict.feedback, notes) if part)
        case FailureKind.MALFORMED_OUTPUT:
            return f"Your previous reply was invalid ({failure.detail}). Return only the JSON."
        case FailureKind.TIMEOUT:
            return "Your previous attempt timed out. Keep the section short and direct."
        case _:
            # A transient provider error says nothing about the draft; resend unchanged.
            return None
