from __future__ import annotations

import json
from pathlib import Path

import pytest

import panel.graph
from panel.cli import gate
from panel.config import Settings
from panel.eval.judge import cohen_kappa, evaluate_judge, load_golden
from panel.eval.recovery import evaluate_recovery, load_scenarios
from panel.llm import FakeModel
from panel.models import Usage, Verdict
from panel.retrieval import EvidenceIndex
from tests.conftest import ROOT

EVAL = ROOT / "data" / "eval"


def test_golden_set_is_balanced_enough_to_mean_something() -> None:
    cases = load_golden(EVAL / "judge_golden.jsonl")
    assert len(cases) >= 20
    assert len({c.id for c in cases}) == len(cases)
    passes = [c for c in cases if c.label == "pass"]
    assert 0.25 <= len(passes) / len(cases) <= 0.5
    assert all(c.criterion for c in cases if c.label == "fail")


def test_kappa() -> None:
    assert cohen_kappa([("pass", "pass"), ("fail", "fail")]) == 1.0
    assert cohen_kappa([("pass", "fail"), ("fail", "pass")]) == -1.0
    assert cohen_kappa([("pass", "pass"), ("pass", "pass")]) == 1.0


async def test_fake_judge_numbers_are_stable(settings: Settings) -> None:
    report = await evaluate_judge(EVAL / "judge_golden.jsonl", FakeModel(), settings)
    assert report.cases == 24
    # A lexical judge: perfect on structure and invented claims, blind to paraphrase and
    # to changed details. These numbers are the documented baseline, not a target.
    assert report.by_mode["structural"].correct == 2
    assert report.by_mode["fabricated"].correct == 3
    assert report.by_mode["paraphrase"].correct == 0
    assert report.by_mode["distorted"].correct == 0
    assert report.accuracy == pytest.approx(0.625)


async def test_every_recovery_scenario_passes(index: EvidenceIndex, settings: Settings) -> None:
    report = await evaluate_recovery(EVAL / "recovery.jsonl", index, settings)
    assert report.scenarios == len(load_scenarios(EVAL / "recovery.jsonl"))
    failures = {r.id: r.mismatches for r in report.results if not r.passed}
    assert failures == {}
    assert report.unsafe_accepts == 0


async def test_recovery_eval_catches_a_pipeline_without_a_judge(
    index: EvidenceIndex, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Negative control: the eval must fail if the judge stops gating drafts."""

    async def rubber_stamp(*args: object, **kwargs: object) -> tuple[Verdict, Usage]:
        return Verdict(passed=True), Usage()

    monkeypatch.setattr(panel.graph, "review", rubber_stamp)
    report = await evaluate_recovery(EVAL / "recovery.jsonl", index, settings)
    assert report.unsafe_accepts > 0
    assert report.passed < report.scenarios
    limits = json.loads((EVAL / "thresholds.json").read_text())
    assert gate(None, report, limits)


def test_gate_requires_thresholds_for_the_model() -> None:
    limits = json.loads((EVAL / "thresholds.json").read_text())
    assert set(limits["judge"]) == {"fake", "anthropic"}
    assert isinstance(limits["recovery"]["max_unsafe_accepts"], int)
    assert Path(EVAL / "recovery.jsonl").exists()
