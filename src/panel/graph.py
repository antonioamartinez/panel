"""The LangGraph pipeline: plan, write in parallel, judge in parallel, retry or escalate.

Work proceeds in rounds. In each round every open section is written (fan-out with `Send`),
the drafts are gathered, every new draft is judged (fan-out again), and `decide` chooses,
per section, between another attempt with feedback and escalation. Rounds repeat until every
section is accepted or escalated, which `max_attempts` guarantees.

Nothing in a node raises for an expected failure. Timeouts, provider errors, invalid output,
refusals, missing evidence and rejections all become a typed `Failure` on the attempt that
hit it, and the routing reads those records. An exception escaping a node is a bug.
"""

from __future__ import annotations

import asyncio
import itertools
import logging
import operator
import time
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Send
from pydantic import BaseModel

from panel.brief import build_report
from panel.checks import structural_issues
from panel.config import Settings, settings_for_run
from panel.llm import build_model
from panel.llm.base import (
    LanguageModel,
    MalformedOutputError,
    ModelCall,
    ProviderError,
    RefusedError,
    Role,
)
from panel.models import (
    Attempt,
    DraftOutput,
    Failure,
    FailureKind,
    Issue,
    JudgeOutput,
    PlanOutput,
    RunReport,
    SectionRecord,
    SectionStatus,
    Subtask,
    Usage,
    Verdict,
)
from panel.persist import (
    RoundView,
    RunView,
    SectionView,
    claim_run,
    release_run,
    saved_settings,
    settings_from,
)
from panel.policy import Escalate, next_action
from panel.prompts import (
    JUDGE_SYSTEM,
    PLANNER_SYSTEM,
    WRITER_SYSTEM,
    JudgeContext,
    Passage,
    PlanContext,
    WriteContext,
    render_judge,
    render_plan,
    render_write,
)
from panel.retrieval import EvidenceIndex


def merge_sections(
    left: dict[str, SectionRecord], right: dict[str, SectionRecord]
) -> dict[str, SectionRecord]:
    """Parallel branches each write only their own section id, so a shallow merge is safe."""
    return {**left, **right}


class WriteJob(TypedDict):
    record: SectionRecord
    feedback: str | None


class JudgeJob(TypedDict):
    record: SectionRecord


class RunState(TypedDict, total=False):
    task: str
    title: str
    order: list[str]  # section ids in plan order
    sections: Annotated[dict[str, SectionRecord], merge_sections]
    plan_failures: Annotated[list[Failure], operator.add]
    plan_usage: Usage
    retries: list[WriteJob]  # overwritten by `decide` each round
    round: int
    report: RunReport


Update = dict[str, Any]


log = logging.getLogger(__name__)


class RunNotFoundError(LookupError):
    """No checkpoint exists for the run id."""


class RunExistsError(ValueError):
    """The run id already has checkpoints; resume it or pick another id."""


class ModelMismatchError(ValueError):
    """A resume would finish the run with a different model than the one that started it."""


class ResumeSettingsError(ValueError):
    """The model or index given to resume was built from settings other than the run's."""


# Settings the caller's model and index are built from, which resume can't change itself.
BUILD_SETTINGS = ("corpus_dir", "call_timeout_s", "anthropic_effort", "anthropic_max_tokens")


async def open_for_resume(
    saver: BaseCheckpointSaver[str], run_id: str, current: Settings
) -> Pipeline:
    """A pipeline for resuming `run_id`, with the index and model built from the settings the
    run started with. `current` supplies the model and the checkpoint file, as in
    `settings_for_run`. A run saved before panel recorded settings uses `current`."""
    saved = await saved_settings(saver, run_id)
    settings = current if saved is None else settings_for_run(saved, current)
    index = EvidenceIndex.from_directory(settings.corpus_dir)
    return Pipeline(build_model(settings), index, settings, saver)


class Pipeline:
    def __init__(
        self,
        model: LanguageModel,
        index: EvidenceIndex,
        settings: Settings,
        checkpointer: BaseCheckpointSaver[str] | None = None,
        *,
        record_settings: Settings | None = None,
    ) -> None:
        self.model = model
        self.index = index
        self.settings = settings
        # What a checkpointed run saves for resume. `panel run --scenario` shortens the call
        # timeout for its injected hangs; a resume runs without the faults, so it saves the
        # settings from before that change.
        self.record_settings = record_settings or settings
        self.checkpointer = checkpointer
        self.graph = self._build()

    # ---- public ---------------------------------------------------------------------

    async def run(self, task: str, run_id: str | None = None) -> RunReport:
        report, _ = await self.run_with_records(task, run_id)
        return report

    async def run_with_records(
        self, task: str, run_id: str | None = None
    ) -> tuple[RunReport, list[SectionRecord]]:
        """Run the graph; also return the full per-section records (drafts, evidence, verdicts).

        With a checkpointer, `run_id` names the run so it can be resumed and inspected later.
        """
        if (run_id is None) != (self.checkpointer is None):
            raise ValueError("pass a run_id exactly when the pipeline has a checkpointer")
        config = self._config(run_id)
        # A second run on the same id would append to the first run's history and mix their
        # rounds, so an existing id is refused. The state check covers runs saved before
        # claims existed; the claim covers two runs that start at the same moment.
        if run_id is not None:
            assert self.checkpointer is not None
            if (await self.graph.aget_state(config)).values or not await claim_run(
                self.checkpointer, run_id
            ):
                raise RunExistsError(run_id)
            config["metadata"] = self._metadata()
        try:
            state = await self.graph.ainvoke(
                {"task": task, "round": 0}, config=config, durability=self._durability()
            )
        except BaseException:  # a cancel (Ctrl-C) too
            # A run that failed before its first checkpoint can't be resumed, so its id is
            # given back rather than left claimed by nothing.
            if (
                run_id is not None
                and self.checkpointer is not None
                and not (await self.graph.aget_state(config)).values
            ):
                await release_run(self.checkpointer, run_id)
            raise
        return self._result(state)

    async def resume(self, run_id: str) -> tuple[RunReport, list[SectionRecord]]:
        """Continue a checkpointed run from its last saved superstep.

        Branches that finished in an interrupted superstep were saved as pending writes, so
        only the work that was lost runs again. A run that already finished returns its
        report without calling a model.

        The graph keeps the settings the run started with, except the model, which must
        match, and the checkpoint file. The model and index are built outside the pipeline,
        so build them from the run's settings with `open_for_resume`, as `panel resume`
        does; a pipeline built from other corpus or model settings is refused.
        """
        snapshot = await self.graph.aget_state(self._config(run_id))
        if not snapshot.values:
            raise RunNotFoundError(run_id)
        saved = settings_from(snapshot.metadata)
        if saved is not None:
            run_settings = settings_for_run(saved, self.settings)
            differ = [
                name
                for name in BUILD_SETTINGS
                if getattr(run_settings, name) != getattr(self.settings, name)
            ]
            if differ:
                raise ResumeSettingsError(
                    f"run {run_id!r} started with other {', '.join(differ)}; "
                    "build the pipeline with open_for_resume"
                )
            self.settings = self.record_settings = run_settings
        config = self._config(run_id)
        started_with = snapshot.metadata.get("panel_model") if snapshot.metadata else None
        if snapshot.next and started_with != self._model_label():
            # The default provider is the fake, so resuming a Claude run without saying so
            # would quietly finish it with fake drafts and verdicts.
            raise ModelMismatchError(
                f"run {run_id!r} started with {started_with}; "
                f"this resume would use {self._model_label()}"
            )
        if snapshot.next:
            config["metadata"] = self._metadata()
            state = await self.graph.ainvoke(None, config=config, durability=self._durability())
        else:
            state = snapshot.values
        return self._result(state)

    async def inspect(self, run_id: str) -> RunView:
        """The run as `decide` left it at the end of each round, plus where it stands now."""
        config = self._config(run_id)
        history = [s async for s in self.graph.aget_state_history(config)]
        if not history:
            raise RunNotFoundError(run_id)
        history.reverse()  # LangGraph lists the newest checkpoint first
        rounds = []
        for before, after in itertools.pairwise(history):
            if before.next != ("decide",):
                continue
            records = [after.values["sections"][sid] for sid in after.values["order"]]
            retried = [job["record"].subtask.id for job in after.values.get("retries", [])]
            rounds.append(
                RoundView(
                    round=before.values["round"],
                    sections=[_section_view(r) for r in records],
                    retried=retried,
                    escalated=[
                        r.subtask.id
                        for r in records
                        if r.status is SectionStatus.ESCALATED
                        and before.values["sections"][r.subtask.id].status
                        is not SectionStatus.ESCALATED
                    ],
                    next=sorted(set(after.next)),
                )
            )
        latest = history[-1]
        report = latest.values.get("report")
        if report is not None and not isinstance(report, RunReport):
            raise TypeError(f"run {run_id!r} stored a {type(report).__name__}, not a RunReport")
        return RunView(
            run_id=run_id,
            finished=not latest.next,
            next=sorted(set(latest.next)),
            rounds=rounds,
            report=report,
        )

    # ---- graph ----------------------------------------------------------------------

    def _build(self) -> CompiledStateGraph[RunState, None, RunState, RunState]:
        g = StateGraph(RunState)
        g.add_node("plan", self.plan)
        g.add_node("write", self.write, input_schema=WriteJob)
        g.add_node("collect", self.collect)
        g.add_node("judge", self.judge, input_schema=JudgeJob)
        g.add_node("decide", self.decide)
        g.add_node("assemble", self.assemble)

        g.add_edge(START, "plan")
        g.add_conditional_edges("plan", self.after_plan, ["write", "assemble"])
        g.add_edge("write", "collect")
        g.add_conditional_edges("collect", self.after_collect, ["judge", "decide"])
        g.add_edge("judge", "decide")
        g.add_conditional_edges("decide", self.after_decide, ["write", "assemble"])
        g.add_edge("assemble", END)
        return g.compile(checkpointer=self.checkpointer)

    # ---- nodes ----------------------------------------------------------------------

    async def plan(self, state: RunState) -> Update:
        s = self.settings
        failures: list[Failure] = []
        usage = Usage()
        feedback: str | None = None
        for _ in range(s.plan_attempts):
            ctx = PlanContext(task=state["task"], max_subtasks=s.max_subtasks, feedback=feedback)
            plan, failure, used = await call_model(
                self.model,
                self.settings.call_timeout_s,
                "planner",
                "plan",
                PLANNER_SYSTEM,
                render_plan(ctx),
                PlanOutput,
                ctx,
            )
            usage = usage + used
            if plan is not None and len(plan.subtasks) > s.max_subtasks:
                failure = Failure(
                    kind=FailureKind.MALFORMED_OUTPUT,
                    detail=f"{len(plan.subtasks)} sections; the limit is {s.max_subtasks}",
                )
            elif plan is not None:
                records = {st.id: SectionRecord(subtask=st) for st in plan.subtasks}
                return {
                    "title": plan.title,
                    "order": list(records),
                    "sections": records,
                    "plan_failures": failures,
                    "plan_usage": usage,
                    "round": 1,
                }
            assert failure is not None
            failures.append(failure)
            if not failure.retryable:
                break
            feedback = failure.detail
        return {"order": [], "sections": {}, "plan_failures": failures, "plan_usage": usage}

    async def write(self, state: WriteJob) -> Update:
        # LangGraph calls nodes with a positional `state`; here it is one section's job.
        job = state
        s = self.settings
        record = job["record"]
        st = record.subtask
        number = len(record.attempts) + 1
        evidence = self.index.evidence(st.query, s.top_k, s.min_evidence_coverage)
        if not evidence:
            failure = Failure(
                kind=FailureKind.NO_EVIDENCE, detail=f"no passage in the corpus covers {st.query!r}"
            )
            attempt = Attempt(number=number, feedback=job["feedback"], failure=failure)
            return self._record(record, attempt, SectionStatus.FAILED)

        ctx = WriteContext(
            subtask=st,
            passages=Passage.from_chunks(evidence),
            min_words=s.min_words,
            max_words=s.max_words,
            feedback=job["feedback"],
        )
        draft, call_failure, usage = await call_model(
            self.model,
            self.settings.call_timeout_s,
            "writer",
            st.id,
            WRITER_SYSTEM,
            render_write(ctx),
            DraftOutput,
            ctx,
        )
        attempt = Attempt(
            number=number,
            feedback=job["feedback"],
            evidence=evidence,
            draft=draft,
            failure=call_failure,
            usage=usage,
        )
        status = SectionStatus.DRAFTED if draft is not None else SectionStatus.FAILED
        return self._record(record, attempt, status)

    def collect(self, state: RunState) -> Update:
        """Join point: runs once per round, after every parallel writer has finished."""
        return {}

    async def judge(self, state: JudgeJob) -> Update:
        record = state["record"]
        attempt = record.last
        assert attempt is not None
        assert attempt.draft is not None
        passages = Passage.from_chunks(attempt.evidence)
        verdict, usage = await review(
            self.model, self.settings, record.subtask, passages, attempt.draft
        )
        rejected = None
        if not verdict.passed:
            rejected = Failure(
                kind=FailureKind.REJECTED,
                detail="; ".join(f"{i.criterion}: {i.detail}" for i in verdict.issues),
            )
        judged = attempt.model_copy(
            update={"verdict": verdict, "failure": rejected, "usage": attempt.usage + usage}
        )
        status = SectionStatus.ACCEPTED if verdict.passed else SectionStatus.FAILED
        return {
            "sections": {
                record.subtask.id: record.model_copy(
                    update={"attempts": [*record.attempts[:-1], judged], "status": status}
                )
            }
        }

    def decide(self, state: RunState) -> Update:
        escalated: dict[str, SectionRecord] = {}
        retries: list[WriteJob] = []
        for sid in state["order"]:
            record = state["sections"][sid]
            if record.status is not SectionStatus.FAILED:
                continue
            action = next_action(record, self.settings.max_attempts)
            if isinstance(action, Escalate):
                escalated[sid] = record.model_copy(
                    update={"status": SectionStatus.ESCALATED, "escalation": action.reason}
                )
            else:
                retries.append(WriteJob(record=record, feedback=action.feedback))
        return {
            "sections": escalated,
            "retries": retries,
            "round": state["round"] + (1 if retries else 0),
        }

    def assemble(self, state: RunState) -> Update:
        order = state.get("order", [])
        records = [state["sections"][sid] for sid in order]
        failures = state.get("plan_failures", [])
        reason = None
        if not order:
            last = failures[-1] if failures else None
            reason = f"planning failed: {last.kind}: {last.detail}" if last else "empty plan"
        report = build_report(
            title=state.get("title", state["task"]),
            records=records,
            planned=bool(order),
            rounds=state.get("round", 0),
            plan_usage=state.get("plan_usage", Usage()),
            plan_failures=failures,
            reason=reason,
        )
        return {"report": report}

    # ---- routing --------------------------------------------------------------------

    def after_plan(self, state: RunState) -> list[Send] | Literal["assemble"]:
        if not state.get("order"):
            return "assemble"
        return [
            Send("write", WriteJob(record=state["sections"][sid], feedback=None))
            for sid in state["order"]
        ]

    def after_collect(self, state: RunState) -> list[Send] | Literal["decide"]:
        jobs = [
            Send("judge", JudgeJob(record=state["sections"][sid]))
            for sid in state["order"]
            if state["sections"][sid].status is SectionStatus.DRAFTED
        ]
        return jobs or "decide"

    def after_decide(self, state: RunState) -> list[Send] | Literal["assemble"]:
        retries = state.get("retries", [])
        if not retries:
            return "assemble"
        return [Send("write", job) for job in retries]

    # ---- helpers --------------------------------------------------------------------

    def _config(self, run_id: str | None) -> RunnableConfig:
        s = self.settings
        # plan and assemble, plus four supersteps per round (write, collect, judge, decide).
        # LangGraph counts the limit per invocation, so a resumed run gets a fresh limit. It
        # still ends, because each section's attempts are kept in the checkpointed state and
        # `decide` escalates once they reach `max_attempts`.
        config: RunnableConfig = {
            "recursion_limit": 4 * s.max_attempts + 6,
            "max_concurrency": s.max_concurrency,
        }
        if run_id is not None:
            if self.checkpointer is None:
                raise ValueError("a run id needs a pipeline built with a checkpointer")
            config["configurable"] = {"thread_id": run_id}
        return config

    def _metadata(self) -> dict[str, Any]:
        # Saved with every checkpoint: the model, so resume can refuse another one, and the
        # settings, so resume finishes the run the way it started. LangGraph keeps only plain
        # values in checkpoint metadata, so the settings go in as a JSON string.
        return {
            "panel_model": self._model_label(),
            "panel_settings": self.record_settings.model_dump_json(),
        }

    def _model_label(self) -> str:
        s = self.settings
        return f"anthropic:{s.anthropic_model}" if s.provider == "anthropic" else s.provider

    def _durability(self) -> Literal["sync"] | None:
        # LangGraph's default writes checkpoints in the background while the next step runs,
        # so a process killed mid-run can lose the latest one. "sync" waits for each write.
        return "sync" if self.checkpointer is not None else None

    @staticmethod
    def _result(state: dict[str, Any]) -> tuple[RunReport, list[SectionRecord]]:
        report = state["report"]
        assert isinstance(report, RunReport)
        records = [state["sections"][sid] for sid in state.get("order", [])]
        return report, records

    @staticmethod
    def _record(record: SectionRecord, attempt: Attempt, status: SectionStatus) -> Update:
        updated = record.model_copy(
            update={"attempts": [*record.attempts, attempt], "status": status}
        )
        return {"sections": {record.subtask.id: updated}}


async def call_model[T: BaseModel](
    model: LanguageModel,
    timeout_s: float,
    role: Role,
    key: str,
    system: str,
    prompt: str,
    output: type[T],
    ctx: BaseModel,
) -> tuple[T | None, Failure | None, Usage]:
    """One model call under a deadline. Expected failures come back as data, not exceptions."""
    call = ModelCall(role=role, key=key, system=system, prompt=prompt, output=output, context=ctx)
    failure: Failure | None = None
    started = time.perf_counter()
    try:
        async with asyncio.timeout(timeout_s):
            reply = await model.complete(call)
    except TimeoutError:
        failure = Failure(kind=FailureKind.TIMEOUT, detail=f"no reply in {timeout_s}s")
    except ProviderError as exc:
        failure = Failure(kind=FailureKind.PROVIDER_ERROR, detail=str(exc))
    except RefusedError as exc:
        failure = Failure(kind=FailureKind.REFUSED, detail=str(exc))
    except MalformedOutputError as exc:
        failure = Failure(kind=FailureKind.MALFORMED_OUTPUT, detail=str(exc))
    seconds = time.perf_counter() - started
    # One key=value line per call, on stderr when PANEL_LOG_LEVEL=INFO, so a long run shows
    # each retry as it happens instead of only in the final report.
    if failure is not None:
        log.info(
            "model_call role=%s key=%s outcome=%s seconds=%.2f detail=%r",
            role,
            key,
            failure.kind.value,
            seconds,
            failure.detail,
        )
        return None, failure, Usage(calls=1)
    usage = Usage(calls=1, input_tokens=reply.input_tokens, output_tokens=reply.output_tokens)
    log.info(
        "model_call role=%s key=%s outcome=ok seconds=%.2f input_tokens=%d output_tokens=%d",
        role,
        key,
        seconds,
        usage.input_tokens,
        usage.output_tokens,
    )
    return reply.value, None, usage


async def review(
    model: LanguageModel,
    settings: Settings,
    subtask: Subtask,
    passages: list[Passage],
    draft: DraftOutput,
) -> tuple[Verdict, Usage]:
    """Judge one draft: deterministic checks first, then the model against the rubric.

    Shared by the pipeline and the judge-agreement eval, so the eval measures exactly the
    code path that gates real drafts.
    """
    s = settings
    usage = Usage()
    # Cheap, certain checks first. A draft that cites a passage it was never given does not
    # need a model to reject it.
    issues = structural_issues(draft, len(passages), min_words=s.min_words, max_words=s.max_words)
    if issues:
        return Verdict(passed=False, issues=issues, feedback=_feedback(issues)), usage

    ctx = JudgeContext(subtask=subtask, passages=passages, draft=draft)
    result: JudgeOutput | None = None
    failure: Failure | None = None
    for _ in range(s.judge_attempts):
        result, failure, used = await call_model(
            model,
            s.call_timeout_s,
            "judge",
            subtask.id,
            JUDGE_SYSTEM,
            render_judge(ctx),
            JudgeOutput,
            ctx,
        )
        usage = usage + used
        if result is not None or (failure is not None and not failure.retryable):
            break
    if result is None:
        # The judge is down, not the writer. Keep a draft that passed every deterministic
        # check, but mark it unverified so the run reports PARTIAL instead of COMPLETE.
        return Verdict(passed=True, verified=False, judge_failure=failure), usage
    issues = [
        Issue(criterion=r.criterion, detail=r.note or "failed")
        for r in result.results
        if not r.passed
    ]
    return Verdict(passed=not issues, issues=issues, feedback=result.feedback), usage


def _section_view(record: SectionRecord) -> SectionView:
    last = record.last
    failure = last.failure if last else None
    return SectionView(
        id=record.subtask.id,
        status=record.status,
        attempts=len(record.attempts),
        last_failure=failure.kind if failure else None,
        detail=record.escalation or (failure.detail if failure else None),
    )


def _feedback(issues: list[Issue]) -> str:
    return "Fix these problems: " + "; ".join(i.detail for i in issues)
