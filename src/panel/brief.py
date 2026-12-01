"""Turn the final graph state into the brief and its run report."""

from __future__ import annotations

import re
from collections.abc import Sequence

from panel.checks import MARKER_RE
from panel.models import (
    TERMINAL,
    Failure,
    RunReport,
    RunStatus,
    SectionRecord,
    SectionStatus,
    SectionSummary,
    Usage,
)
from panel.retrieval import Chunk


def run_status(records: Sequence[SectionRecord], planned: bool) -> RunStatus:
    accepted = [r for r in records if r.status is SectionStatus.ACCEPTED]
    if not planned or not accepted:
        return RunStatus.FAILED
    if len(accepted) == len(records) and all(r.verified for r in accepted):
        return RunStatus.COMPLETE
    return RunStatus.PARTIAL


def render_markdown(title: str, records: Sequence[SectionRecord]) -> str:
    """Accepted sections in plan order, citations renumbered across the whole brief."""
    numbers: dict[str, int] = {}
    sources: list[Chunk] = []
    out = [f"# {title}"]

    for record in records:
        last = record.last
        if record.status is not SectionStatus.ACCEPTED or last is None or last.draft is None:
            continue
        evidence = last.evidence

        def renumber(match: re.Match[str], evidence: list[Chunk] = evidence) -> str:
            n = int(match.group(1))
            if not 1 <= n <= len(evidence):
                return "[?]"  # unreachable past the structural checks; never crash the brief
            chunk = evidence[n - 1]
            if chunk.id not in numbers:
                numbers[chunk.id] = len(numbers) + 1
                sources.append(chunk)
            return f"[{numbers[chunk.id]}]"

        body = MARKER_RE.sub(renumber, last.draft.body)
        note = "" if record.verified else "\n\n*Not reviewed by the model judge (it was down).*"
        out.append(f"## {record.subtask.title}\n\n{body}{note}")

    escalated = [r for r in records if r.status is SectionStatus.ESCALATED]
    if escalated:
        items = "\n".join(f"- **{r.subtask.title}**: {r.escalation}" for r in escalated)
        out.append(f"## Open items\n\n{items}")
    if sources:
        refs = "\n".join(
            f'[{i}] {c.title}, section "{c.section}"' for i, c in enumerate(sources, 1)
        )
        out.append(f"## Sources\n\n{refs}")
    return "\n\n".join(out) + "\n"


def build_report(
    *,
    title: str,
    records: Sequence[SectionRecord],
    planned: bool,
    rounds: int,
    plan_usage: Usage,
    plan_failures: Sequence[Failure],
    reason: str | None = None,
) -> RunReport:
    assert all(r.status in TERMINAL for r in records), "assemble ran with open sections"
    usage = plan_usage
    for r in records:
        for a in r.attempts:
            usage = usage + a.usage
    summaries = [
        SectionSummary(
            id=r.subtask.id,
            title=r.subtask.title,
            status=r.status,
            verified=r.verified,
            attempts=len(r.attempts),
            failures=[a.failure.kind for a in r.attempts if a.failure],
            escalation=r.escalation,
        )
        for r in records
    ]
    return RunReport(
        status=run_status(records, planned),
        title=title,
        markdown=render_markdown(title, records) if planned else "",
        rounds=rounds,
        sections=summaries,
        plan_failures=[f.kind for f in plan_failures],
        usage=usage,
        reason=reason,
    )
