"""Judge-agreement eval: does the judge agree with hand labels on drafts of known quality?

Each golden case is a section heading, its key points, the source passages and a draft that
is labelled pass or fail. Failing drafts are built to break one thing: an invented claim, a
changed detail, a wrong citation, a missed key point, drift off the heading, or a structural
fault. The judge runs through `review`, the exact function that gates drafts in the
pipeline, so a number here is a number about the real code path.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from panel.config import Settings
from panel.graph import review
from panel.llm.base import LanguageModel
from panel.models import DraftOutput, Subtask
from panel.prompts import Passage


class GoldenPassage(BaseModel):
    source: str
    text: str


class GoldenCase(BaseModel):
    id: str
    mode: str
    label: Literal["pass", "fail"]
    criterion: str | None  # what a failing draft gets wrong
    subtask: Subtask
    passages: list[GoldenPassage]
    draft: str
    note: str


class CaseResult(BaseModel):
    id: str
    mode: str
    label: Literal["pass", "fail"]
    predicted: Literal["pass", "fail", "unavailable"]
    correct: bool
    named_criterion: bool | None  # for true rejections: did the judge name the labelled fault
    issues: list[str]
    judge_failure: str | None = None  # why the judge gave no verdict, when it gave none


class ModeScore(BaseModel):
    cases: int
    correct: int


class JudgeReport(BaseModel):
    model: str
    cases: int
    accuracy: float
    kappa: float
    false_accept_rate: float  # labelled fail, judged pass: the costly error
    false_reject_rate: float  # labelled pass, judged fail: costs a retry
    criterion_match: float  # of correct rejections, share that named the labelled criterion
    unavailable: int
    calls: int
    input_tokens: int
    output_tokens: int
    by_mode: dict[str, ModeScore]
    results: list[CaseResult]


def load_golden(path: Path) -> list[GoldenCase]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [GoldenCase.model_validate_json(line) for line in lines if line.strip()]


def cohen_kappa(pairs: Sequence[tuple[str, str]]) -> float:
    """Agreement beyond chance between labels and predictions over two classes."""
    n = len(pairs)
    if n == 0:
        return 0.0
    observed = sum(a == b for a, b in pairs) / n
    expected = sum(
        (sum(a == c for a, _ in pairs) / n) * (sum(b == c for _, b in pairs) / n)
        for c in ("pass", "fail")
    )
    return 1.0 if expected == 1 else (observed - expected) / (1 - expected)


async def evaluate_judge(path: Path, model: LanguageModel, settings: Settings) -> JudgeReport:
    results: list[CaseResult] = []
    calls = input_tokens = output_tokens = 0
    for case in load_golden(path):
        passages = [
            Passage(number=i, source=p.source, text=p.text)
            for i, p in enumerate(case.passages, start=1)
        ]
        verdict, usage = await review(
            model, settings, case.subtask, passages, DraftOutput(body=case.draft)
        )
        calls += usage.calls
        input_tokens += usage.input_tokens
        output_tokens += usage.output_tokens
        predicted: Literal["pass", "fail", "unavailable"] = (
            "unavailable" if not verdict.verified else "pass" if verdict.passed else "fail"
        )
        named = None
        if case.label == "fail" and predicted == "fail":
            named = any(i.criterion == case.criterion for i in verdict.issues)
        results.append(
            CaseResult(
                id=case.id,
                mode=case.mode,
                label=case.label,
                predicted=predicted,
                correct=predicted == case.label,
                named_criterion=named,
                issues=[f"{i.criterion}: {i.detail}" for i in verdict.issues],
                judge_failure=(
                    f"{verdict.judge_failure.kind.value}: {verdict.judge_failure.detail}"
                    if verdict.judge_failure
                    else None
                ),
            )
        )

    scored = [r for r in results if r.predicted != "unavailable"]
    pairs = [(r.label, r.predicted) for r in scored]
    fails = [r for r in scored if r.label == "fail"]
    passes = [r for r in scored if r.label == "pass"]
    rejected = [r for r in fails if r.predicted == "fail"]
    modes: dict[str, ModeScore] = defaultdict(lambda: ModeScore(cases=0, correct=0))
    for r in results:
        score = modes[r.mode]
        score.cases += 1
        score.correct += r.correct

    def ratio(num: int, den: int) -> float:
        return round(num / den, 3) if den else 0.0

    return JudgeReport(
        model=model.name,
        cases=len(results),
        accuracy=ratio(sum(r.correct for r in scored), len(scored)),
        kappa=round(cohen_kappa(pairs), 3),
        false_accept_rate=ratio(sum(r.predicted == "pass" for r in fails), len(fails)),
        false_reject_rate=ratio(sum(r.predicted == "fail" for r in passes), len(passes)),
        criterion_match=ratio(sum(bool(r.named_criterion) for r in rejected), len(rejected)),
        unavailable=len(results) - len(scored),
        calls=calls,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        by_mode=dict(modes),
        results=results,
    )
