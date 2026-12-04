# Architecture

panel is one LangGraph `StateGraph` (`Pipeline` in `src/panel/graph.py`) wrapped by a small
CLI. The graph only talks to a `LanguageModel` protocol and an `EvidenceIndex`, so the same
pipeline runs against Claude, against the offline `FakeModel`, or against either one wrapped
in a `FaultInjector`. Both evaluations drive that same code: the judge eval calls `review`,
the function that gates drafts inside the graph, and the recovery eval runs the full
`Pipeline` with faults injected.

The node-by-node flow (plan, write, collect, judge, decide, assemble) is drawn in the
README. This diagram shows the modules and what passes between them.

```mermaid
flowchart LR
    subgraph cli ["cli.py"]
        run["panel run"]
        evalcmd["panel eval --gate"]
    end

    settings["config.Settings<br/>PANEL_* env vars"]
    corpus[("data/corpus")]
    evaldata[("data/eval<br/>judge_golden, judge_heldout,<br/>recovery, thresholds")]

    subgraph llm ["llm/"]
        protocol["LanguageModel protocol"]
        anthropic["AnthropicModel<br/>structured outputs"]
        fake["FakeModel"]
        faults["FaultInjector"]
    end

    subgraph retrieval ["retrieval/"]
        index["EvidenceIndex<br/>BM25Retriever + TermStats coverage"]
    end

    subgraph pipeline ["graph.py: Pipeline"]
        nodes["plan, write, collect,<br/>judge, decide, assemble"]
        callmodel["call_model<br/>deadline, exceptions to Failure"]
        review["review"]
    end

    checks["checks.structural_issues"]
    policy["policy.next_action<br/>Retry or Escalate"]
    brief["brief.build_report<br/>render_markdown, run_status"]
    report["RunReport<br/>markdown, per-section attempts"]

    subgraph evals ["eval/"]
        judgeeval["evaluate_judge"]
        recovery["evaluate_recovery"]
    end

    run --> settings
    settings --> protocol
    protocol --- anthropic
    protocol --- fake
    faults -- "wraps" --> protocol
    corpus --> index
    run --> nodes
    index -- "passages or none" --> nodes
    nodes --> callmodel
    callmodel --> protocol
    nodes -- "judge node" --> review
    review -- "first" --> checks
    review -- "then" --> callmodel
    nodes -- "decide node" --> policy
    nodes -- "assemble node" --> brief
    brief --> report

    evalcmd --> judgeeval
    evalcmd --> recovery
    evaldata --> judgeeval
    evaldata --> recovery
    judgeeval -- "same function as the graph" --> review
    recovery -- "full graph, FakeModel + FaultInjector" --> nodes
    evaldata -- "thresholds.json" --> evalcmd
```

The state that flows through the graph is `RunState`, a `TypedDict`. Its `sections` field is
a dict of `SectionRecord` keyed by section id, merged by the `merge_sections` reducer, so
parallel `write` and `judge` branches each update only their own section. A `SectionRecord`
keeps every `Attempt`: the feedback it was given, the evidence, the draft, any `Failure`, and
the judge's `Verdict`. The run report is built from those records, which is why it can say
exactly what happened to each section.

## Decisions

These record choices that are already in the code.

### ADR 1: Rounds with a barrier instead of a free-running loop per section

**Context.** Each section needs write, judge and maybe retry. The simplest shape is an
independent loop per section. That makes the attempt budget, the recursion limit and any
run-wide policy harder to reason about, because no single step ever sees every section at
once.

**Decision.** The graph runs in rounds. `write` fans out with `Send`, `collect` is a join
that LangGraph runs once after every writer in the round has finished, `judge` fans out over
new drafts, and one `decide` step routes every failed section. The recursion limit passed
to `ainvoke` is derived from `max_attempts` (`4 * max_attempts + 6`).

**Consequences.** Traces read as rounds and a routing bug cannot loop forever. A policy that
needs the whole picture, such as stopping a run where most sections fail, has one obvious
home in `decide`. The cost is that a fast section waits for the slowest writer in its round.
That is fine for a handful of sections; at hundreds, the retry loop would belong in a
per-section subgraph.

### ADR 2: Expected failures are typed data, and retry policy is a pure function

**Context.** Every model call can time out, fail at the provider, refuse, or return output
that does not validate. If nodes raised on these, routing would depend on exception
handling spread across the graph, and the retry rules could only be tested by running it.

**Decision.** `call_model` wraps each call in `asyncio.timeout` and converts each expected
outcome into a `Failure` with a `FailureKind` (`timeout`, `provider_error`,
`malformed_output`, `refused`; nodes add `rejected` and `no_evidence`). Nodes record the
failure on the attempt and set the section status. `policy.next_action` maps a
`SectionRecord` to `Retry(feedback)` or `Escalate(reason)`, and `feedback_for` decides what
the writer hears for each failure kind. Refusals and missing evidence escalate on first
sight because a retry cannot change them.

**Consequences.** The policy is unit tested without a graph or a model. An exception that
escapes a node is a bug by definition, and the tests would surface it. A run never crashes
on a bad section: it ends `complete`, `partial` or `failed`, and an escalated section shows
up in the brief's "Open items" with its reason.

### ADR 3: Deterministic checks gate the model judge, and a judge outage ships work marked unverified

**Context.** Some faults are certain and free to detect: a citation to a passage that was
never provided, a sentence with no citation, a length outside the budget. Others need
judgment. Separately, the judge itself can be down, and blocking every draft on it would
throw away good work.

**Decision.** `review` runs `checks.structural_issues` first and rejects on any hit without
a model call. Only drafts that pass reach the model judge, which scores `supported`,
`complete` and `focused`. If the judge fails `judge_attempts` times on a draft that passed
every deterministic check, the draft is accepted with `verified=False`, and
`brief.run_status` will not report the run as `complete`.

**Consequences.** The model judge only rules on questions that need it, which saves calls.
A judge outage degrades the run
to `partial` with the unverified sections labelled in both the brief and the report. The
alternative, shipping nothing, was rejected because the status already makes the gap
impossible to miss.

### ADR 4: One narrow model interface, with a fake that goes through the same validation

**Context.** CI has no API key, and tests that parse prompts back into data are brittle.
The pipeline still has to be exercised end to end, including schema validation, on every
commit.

**Decision.** `LanguageModel` has one method, `complete(ModelCall) -> ModelReply`. A
`ModelCall` carries the rendered prompt for Claude and the typed context it was rendered
from. `FakeModel` reads the typed context and round-trips its output through the same
`parse_output` JSON validation that `AnthropicModel` uses. `AnthropicModel` requests
structured outputs with a schema from `strict_schema`, maps refusals, truncation and API
errors onto the typed exceptions, and is tested against a stub client. `FaultInjector`
wraps any `LanguageModel` and misbehaves on a schedule keyed by role, section and call
number.

**Consequences.** A wire-model change breaks the fake in the same place it would break
production, and the recovery eval can inject faults into the real graph without touching
it. The limit is that everything CI measures about writing quality comes from a fake that
quotes its sources, so the recovery eval proves control flow, not that Claude's second
draft is better than its first.
