"""Command line: run a brief, run the evals, or print the graph."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from panel.config import DEMO_TASK, Settings
from panel.eval.judge import JudgeReport, evaluate_judge
from panel.eval.recovery import RecoveryReport, evaluate_recovery, load_scenarios
from panel.graph import (
    ModelMismatchError,
    Pipeline,
    RunExistsError,
    RunNotFoundError,
    open_for_resume,
)
from panel.llm import FakeModel, FaultInjector, build_model
from panel.models import RunReport
from panel.persist import RunView, open_checkpointer
from panel.retrieval import EvidenceIndex

EVAL_DIR = Path("data/eval")
# The golden set is the one the README has reported on since the first run. The held-out set
# was written after the judge prompt changed, so a prompt tuned on the golden set is still
# measured on drafts it has never been checked against.
JUDGE_SETS = {"golden": "judge_golden.jsonl", "heldout": "judge_heldout.jsonl"}


def _settings(args: argparse.Namespace) -> Settings:
    settings = Settings()
    if getattr(args, "provider", None):
        settings = settings.model_copy(update={"provider": args.provider})
    return settings


def _trace(report: RunReport) -> str:
    rows = [("section", "status", "attempts", "failures")]
    for s in report.sections:
        status = s.status.value + ("" if s.verified or s.status != "accepted" else " (unverified)")
        rows.append((s.id, status, str(s.attempts), ", ".join(f.value for f in s.failures) or "-"))
    widths = [max(len(r[i]) for r in rows) for i in range(4)]
    lines = ["  ".join(c.ljust(w) for c, w in zip(r, widths, strict=True)).rstrip() for r in rows]
    u = report.usage
    lines.append(
        f"\nrun {report.status.value} in {report.rounds} round(s), {u.calls} model calls, "
        f"{u.input_tokens} input / {u.output_tokens} output tokens"
    )
    if report.plan_failures:
        lines.append(f"planner failures: {', '.join(f.value for f in report.plan_failures)}")
    if report.reason:
        lines.append(f"reason: {report.reason}")
    return "\n".join(lines)


async def _run(args: argparse.Namespace) -> int:
    settings = recorded = _settings(args)
    index = EvidenceIndex.from_directory(settings.corpus_dir)
    model = build_model(settings)
    task = args.task or DEMO_TASK
    if args.scenario:
        scenarios = {s.id: s for s in load_scenarios(EVAL_DIR / "recovery.jsonl")}
        if args.scenario not in scenarios:
            print(f"unknown scenario {args.scenario!r}; choose from {sorted(scenarios)}")
            return 2
        scenario = scenarios[args.scenario]
        model = FaultInjector(model, scenario.faults)
        task = args.task or scenario.task
        settings = settings.model_copy(update={"call_timeout_s": 0.5})
    if args.run_id:
        async with open_checkpointer(_db(args, settings)) as saver:
            try:
                pipeline = Pipeline(model, index, settings, saver, record_settings=recorded)
                report = await pipeline.run(task, args.run_id)
            except RunExistsError:
                print(f"run {args.run_id!r} already exists; use `panel resume` or a new id")
                return 2
    else:
        report = await Pipeline(model, index, settings).run(task)
    return _print_report(report, as_json=args.json)


def _db(args: argparse.Namespace, settings: Settings) -> Path:
    return Path(args.db) if args.db else settings.checkpoint_db


def _print_report(report: RunReport, *, as_json: bool) -> int:
    if as_json:
        print(report.model_dump_json(indent=2))
    else:
        print(report.markdown or "(no brief)")
        print(_trace(report))
    return 0 if report.status != "failed" else 1


async def _resume(args: argparse.Namespace) -> int:
    settings = _settings(args)
    db = _db(args, settings)
    if not db.is_file():  # reading must not create an empty database
        print(f"no saved run {args.run_id!r} in {db}")
        return 2
    async with open_checkpointer(db) as saver:
        # The run finishes with the corpus, limits and model options it started with.
        try:
            pipeline = await open_for_resume(saver, args.run_id, settings)
        except ValidationError as exc:
            print(f"run {args.run_id!r} saved settings this version rejects:\n{exc}")
            return 2
        try:
            report, _ = await pipeline.resume(args.run_id)
        except RunNotFoundError:
            print(f"no saved run {args.run_id!r} in {db}")
            return 2
        except ModelMismatchError as exc:
            print(f"{exc}; pass the same --provider and PANEL_ANTHROPIC_MODEL as the run")
            return 2
    return _print_report(report, as_json=args.json)


def _rounds_text(view: RunView) -> str:
    lines = []
    for r in view.rounds:
        lines.append(f"round {r.round}")
        rows = [("section", "status", "attempts", "last failure")]
        rows += [
            (s.id, s.status.value, str(s.attempts), s.last_failure.value if s.last_failure else "-")
            for s in r.sections
        ]
        widths = [max(len(row[i]) for row in rows) for i in range(4)]
        lines += [
            "  " + "  ".join(c.ljust(w) for c, w in zip(row, widths, strict=True)).rstrip()
            for row in rows
        ]
        if r.retried:
            lines.append(f"  retrying: {', '.join(r.retried)}")
        if r.escalated:
            lines.append(f"  escalated: {', '.join(r.escalated)}")
        lines.append("")
    if view.finished and view.report is not None:
        lines.append(f"run {view.report.status.value} in {view.report.rounds} round(s)")
    elif view.finished:
        lines.append("run finished")
    else:
        lines.append(f"run unfinished; resume would run: {', '.join(view.next)}")
    return "\n".join(lines)


async def _rounds(args: argparse.Namespace) -> int:
    settings = _settings(args)
    db = _db(args, settings)
    if not db.is_file():
        print(f"no saved run {args.run_id!r} in {db}")
        return 2
    index = EvidenceIndex.from_directory(settings.corpus_dir)
    async with open_checkpointer(db) as saver:
        # Inspection reads checkpoints only; the model is never called.
        pipeline = Pipeline(FakeModel(), index, settings, saver)
        try:
            view = await pipeline.inspect(args.run_id)
        except RunNotFoundError:
            print(f"no saved run {args.run_id!r} in {db}")
            return 2
    print(view.model_dump_json(indent=2) if args.json else _rounds_text(view))
    return 0


def _check(name: str, value: float, limit: float, *, at_most: bool) -> str | None:
    ok = value <= limit if at_most else value >= limit
    return None if ok else f"{name} {value} {'>' if at_most else '<'} {limit}"


def gate(
    judges: dict[str, JudgeReport], recovery: RecoveryReport | None, limits: dict[str, Any]
) -> list[str]:
    problems: list[str | None] = []
    if recovery is not None:
        r = limits["recovery"]
        rate = recovery.passed / recovery.scenarios if recovery.scenarios else 0.0
        problems += [
            _check("recovery pass rate", rate, r["min_pass_rate"], at_most=False),
            _check(
                "unsafe accepts", recovery.unsafe_accepts, r["max_unsafe_accepts"], at_most=True
            ),
            _check(
                "attempt bound violations",
                recovery.bound_violations,
                r["max_bound_violations"],
                at_most=True,
            ),
            _check(
                "spurious escalations",
                recovery.spurious_escalations,
                r["max_spurious_escalations"],
                at_most=True,
            ),
        ]
    for name, judge in judges.items():
        j = limits["judge"].get(name, {}).get(judge.model)
        if j is None:
            problems.append(f"no judge thresholds for set {name!r} and model {judge.model!r}")
            continue
        problems += [
            _check(f"{name} judge accuracy", judge.accuracy, j["min_accuracy"], at_most=False),
            _check(
                f"{name} judge false accept rate",
                judge.false_accept_rate,
                j["max_false_accept_rate"],
                at_most=True,
            ),
        ]
    return [p for p in problems if p]


def _print_judge(name: str, r: JudgeReport) -> None:
    print(f"judge agreement, {name} set ({r.model}, {r.cases} hand-labelled drafts)")
    print(
        f"  accuracy {r.accuracy:.3f}  kappa {r.kappa:.3f}  false accept {r.false_accept_rate:.3f}"
        f"  false reject {r.false_reject_rate:.3f}  named the fault {r.criterion_match:.3f}"
    )
    if r.unavailable:
        print(f"  judge unavailable on {r.unavailable} case(s)")
    for mode, s in r.by_mode.items():
        print(f"  {mode:<12} {s.correct}/{s.cases}")
    # Every disagreement with the judge's own reasons, so a run shows why without the JSON.
    for res in r.results:
        if not res.correct:
            why = "; ".join(res.issues) or res.judge_failure or "no issues raised"
            print(f"  WRONG {res.id}: labelled {res.label}, judged {res.predicted}: {why}")


def _print_recovery(r: RecoveryReport) -> None:
    print(f"failure recovery ({r.scenarios} fault scenarios, real graph, fake model)")
    print(
        f"  scenarios passed {r.passed}/{r.scenarios}  recovered {r.recovery_rate:.3f}"
        f"  escalation recall {r.escalation_recall:.3f}  spurious escalations"
        f" {r.spurious_escalations}  unsafe accepts {r.unsafe_accepts}"
    )
    print(f"  model calls per run: {r.mean_calls} mean, {r.clean_calls} with no faults")
    for res in r.results:
        if not res.passed:
            print(f"  FAIL {res.id}: {'; '.join(res.mismatches + res.unsafe_accepts)}")


async def _evaluate(
    args: argparse.Namespace,
) -> tuple[dict[str, JudgeReport], RecoveryReport | None]:
    settings = _settings(args)
    judges: dict[str, JudgeReport] = {}
    recovery = None
    if args.only in (None, "judge"):
        model = build_model(settings)
        for name, filename in JUDGE_SETS.items():
            judges[name] = await evaluate_judge(EVAL_DIR / filename, model, settings)
    if args.only in (None, "recovery"):
        index = EvidenceIndex.from_directory(settings.corpus_dir)
        recovery = await evaluate_recovery(EVAL_DIR / "recovery.jsonl", index, settings)
    return judges, recovery


def _eval(args: argparse.Namespace) -> int:
    judges, recovery = asyncio.run(_evaluate(args))
    for name, report in judges.items():
        _print_judge(name, report)
    if recovery:
        _print_recovery(recovery)
    if args.json:
        golden, heldout = judges.get("golden"), judges.get("heldout")
        out = {
            "judge": golden.model_dump(mode="json") if golden else None,
            "judge_heldout": heldout.model_dump(mode="json") if heldout else None,
            "recovery": recovery.model_dump(mode="json") if recovery else None,
        }
        Path(args.json).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    if args.gate:
        limits = json.loads((EVAL_DIR / "thresholds.json").read_text(encoding="utf-8"))
        problems = gate(judges, recovery, limits)
        for p in problems:
            print(f"gate: {p}")
        print("gate: passed" if not problems else "gate: FAILED")
        return 1 if problems else 0
    return 0


def _graph(_: argparse.Namespace) -> int:
    settings = Settings()
    index = EvidenceIndex.from_directory(settings.corpus_dir)
    print(Pipeline(FakeModel(), index, settings).graph.get_graph().draw_mermaid())
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="panel", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="write a brief")
    run.add_argument("task", nargs="?", help="'Title: section; section; ...' (default: demo)")
    run.add_argument("--provider", choices=["fake", "anthropic"])
    run.add_argument("--scenario", help="inject the faults of a recovery scenario")
    run.add_argument("--json", action="store_true", help="print the run report as JSON")
    run.add_argument("--run-id", help="checkpoint the run under this id so it can be resumed")
    run.add_argument("--db", help="checkpoint file (default: PANEL_CHECKPOINT_DB)")

    resume = sub.add_parser("resume", help="continue a checkpointed run from its last step")
    resume.add_argument("run_id")
    resume.add_argument("--provider", choices=["fake", "anthropic"])
    resume.add_argument("--db", help="checkpoint file (default: PANEL_CHECKPOINT_DB)")
    resume.add_argument("--json", action="store_true", help="print the run report as JSON")

    rounds = sub.add_parser("rounds", help="show a checkpointed run round by round")
    rounds.add_argument("run_id")
    rounds.add_argument("--db", help="checkpoint file (default: PANEL_CHECKPOINT_DB)")
    rounds.add_argument("--json", action="store_true", help="print the rounds as JSON")

    ev = sub.add_parser("eval", help="judge agreement and failure recovery")
    ev.add_argument("--provider", choices=["fake", "anthropic"], help="model for the judge eval")
    ev.add_argument("--only", choices=["judge", "recovery"])
    ev.add_argument("--json", metavar="PATH", help="write the full report as JSON")
    ev.add_argument("--gate", action="store_true", help="exit 1 if a threshold is missed")

    sub.add_parser("graph", help="print the graph as mermaid")

    args = parser.parse_args(argv)
    # Logs go to stderr so they never mix with a brief or --json on stdout.
    level = os.environ.get("PANEL_LOG_LEVEL", "WARNING").upper()
    if level not in logging.getLevelNamesMapping():
        print(f"PANEL_LOG_LEVEL={level!r} is not a logging level", file=sys.stderr)
        return 2
    logging.basicConfig(stream=sys.stderr, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    logging.getLogger("panel").setLevel(level)
    if args.command == "run":
        return asyncio.run(_run(args))
    if args.command == "resume":
        return asyncio.run(_resume(args))
    if args.command == "rounds":
        return asyncio.run(_rounds(args))
    if args.command == "eval":
        return _eval(args)
    return _graph(args)


if __name__ == "__main__":
    sys.exit(main())
