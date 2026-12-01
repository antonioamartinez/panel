from __future__ import annotations

import json
from pathlib import Path

import pytest

import panel.graph
from panel.cli import gate
from panel.config import Settings
from panel.eval.judge import JudgeReport, cohen_kappa, evaluate_judge, load_golden
from panel.eval.recovery import evaluate_recovery, load_scenarios
from panel.llm import FakeModel, Fault, FaultInjector, FaultKind
from panel.models import Usage, Verdict
from panel.retrieval import EvidenceIndex
from tests.conftest import ROOT

EVAL = ROOT / "data" / "eval"


@pytest.mark.parametrize("name", ["judge_golden.jsonl", "judge_heldout.jsonl"])
def test_judge_sets_are_balanced_enough_to_mean_something(name: str) -> None:
    cases = load_golden(EVAL / name)
    assert len(cases) >= 20
    assert len({c.id for c in cases}) == len(cases)
    passes = [c for c in cases if c.label == "pass"]
    assert 0.25 <= len(passes) / len(cases) <= 0.5
    assert sum(c.mode == "paraphrase" for c in passes) >= 2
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
    # Of the five distortions, it only "catches" the two relabelled paraphrases, and only
    # because their wording differs from the source.
    assert report.by_mode["distorted"].correct == 2
    assert report.accuracy == pytest.approx(0.708)


def test_heldout_set_shares_no_draft_or_passage_with_the_golden_set() -> None:
    golden = load_golden(EVAL / "judge_golden.jsonl")
    heldout = load_golden(EVAL / "judge_heldout.jsonl")
    assert not {c.draft for c in golden} & {c.draft for c in heldout}
    golden_passages = {p.text for c in golden for p in c.passages}
    assert not golden_passages & {p.text for c in heldout for p in c.passages}


async def test_fake_judge_heldout_baseline(settings: Settings) -> None:
    report = await evaluate_judge(EVAL / "judge_heldout.jsonl", FakeModel(), settings)
    assert report.cases == 20
    assert report.by_mode["distorted"].correct == 0  # still blind to changed details
    assert report.accuracy == pytest.approx(0.65)


async def test_judge_outage_is_reported_with_its_cause(settings: Settings) -> None:
    down = FaultInjector(
        FakeModel(), [Fault(role="judge", calls="always", kind=FaultKind.PROVIDER_ERROR)]
    )
    report = await evaluate_judge(EVAL / "judge_heldout.jsonl", down, settings)
    assert report.unavailable == report.cases
    assert all(r.predicted == "unavailable" for r in report.results)
    assert all((r.judge_failure or "").startswith("provider_error") for r in report.results)


def test_gate_checks_each_judge_set_separately() -> None:
    limits = json.loads((EVAL / "thresholds.json").read_text())

    def report(false_accept: float) -> JudgeReport:
        return JudgeReport(
            model="anthropic",
            cases=20,
            accuracy=0.9,
            kappa=0.8,
            false_accept_rate=false_accept,
            false_reject_rate=0.0,
            criterion_match=1.0,
            unavailable=0,
            calls=20,
            input_tokens=0,
            output_tokens=0,
            by_mode={},
            results=[],
        )

    assert gate({"golden": report(0.0), "heldout": report(0.0)}, None, limits) == []
    problems = gate({"golden": report(0.0), "heldout": report(0.1)}, None, limits)
    assert problems == ["heldout judge false accept rate 0.1 > 0.0"]
    assert gate({"other": report(0.0)}, None, limits)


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
    assert gate({}, report, limits)


def test_gate_requires_thresholds_for_the_model() -> None:
    limits = json.loads((EVAL / "thresholds.json").read_text())
    assert set(limits["judge"]) == {"golden", "heldout"}
    for judge_set in limits["judge"].values():
        assert set(judge_set) == {"fake", "anthropic"}
        assert judge_set["anthropic"]["max_false_accept_rate"] == 0.0
    assert isinstance(limits["recovery"]["max_unsafe_accepts"], int)
    assert Path(EVAL / "recovery.jsonl").exists()
