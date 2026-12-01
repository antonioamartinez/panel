"""Prompt contexts and their rendering. Each role gets a typed context and a system prompt."""

from __future__ import annotations

from pydantic import BaseModel

from panel.models import DraftOutput, Subtask
from panel.retrieval import Chunk


class Passage(BaseModel):
    number: int  # 1-based, matches the [n] markers in the draft
    source: str  # "PEP 526: Specification"
    text: str

    @classmethod
    def from_chunks(cls, chunks: list[Chunk]) -> list[Passage]:
        return [
            cls(number=i, source=f"{c.title}: {c.section}", text=c.text)
            for i, c in enumerate(chunks, start=1)
        ]


class PlanContext(BaseModel):
    task: str
    max_subtasks: int
    feedback: str | None = None


class WriteContext(BaseModel):
    subtask: Subtask
    passages: list[Passage]
    min_words: int
    max_words: int
    feedback: str | None = None


class JudgeContext(BaseModel):
    subtask: Subtask
    passages: list[Passage]
    draft: DraftOutput


PLANNER_SYSTEM = """\
You plan short technical briefs that are written from a fixed document corpus.
Split the task into independent sections that different writers can draft in parallel
without reading each other's work. Each section gets a kebab-case id, a heading, a search
query that will find its evidence, and one to four concrete key points it must cover.
Do not add an introduction or conclusion section. Return only the requested JSON."""

WRITER_SYSTEM = """\
You write one section of a technical brief using only the numbered passages provided.
Write a single paragraph. Every sentence must end with at least one citation marker such as
[2], placed before the final period, and may only cite passages that support it. Do not use
outside knowledge. If the passages do not support a key point, leave that point out rather
than guess. Return only the requested JSON."""

JUDGE_SYSTEM = """\
You review one section of a technical brief against its numbered source passages.
Score each criterion independently and be strict:
- supported: every claim is stated or directly implied by the passage it cites.
- complete: the section covers the listed key points the passages support.
- focused: the section stays on its heading, with no filler or unrelated material.
For each failed criterion, give a one-sentence note naming the sentence or point at fault.
In feedback, tell the writer exactly what to change. Return only the requested JSON."""


def _passages(passages: list[Passage]) -> str:
    return "\n\n".join(f"[{p.number}] ({p.source})\n{p.text}" for p in passages)


def render_plan(ctx: PlanContext) -> str:
    lines = [f"Task: {ctx.task}", f"Use at most {ctx.max_subtasks} sections."]
    if ctx.feedback:
        lines.append(f"Your previous plan was rejected: {ctx.feedback}")
    return "\n".join(lines)


def render_write(ctx: WriteContext) -> str:
    points = "\n".join(f"- {p}" for p in ctx.subtask.key_points)
    parts = [
        f"Section heading: {ctx.subtask.title}",
        f"Key points to cover:\n{points}",
        f"Length: {ctx.min_words} to {ctx.max_words} words.",
        f"Passages:\n\n{_passages(ctx.passages)}",
    ]
    if ctx.feedback:
        parts.append(f"A reviewer rejected your previous draft. Fix this:\n{ctx.feedback}")
    return "\n\n".join(parts)


def render_judge(ctx: JudgeContext) -> str:
    points = "\n".join(f"- {p}" for p in ctx.subtask.key_points)
    return "\n\n".join(
        [
            f"Section heading: {ctx.subtask.title}",
            f"Key points:\n{points}",
            f"Passages:\n\n{_passages(ctx.passages)}",
            f"Draft:\n{ctx.draft.body}",
        ]
    )
