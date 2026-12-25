# panel

Multi-agent LLM pipelines fail in ordinary ways: a call times out, the provider returns a
529, the model sends broken JSON, or a draft cites a passage that never said what the draft
claims. Most pipelines either crash on these or ship the output without saying which parts
were checked. panel is a LangGraph pipeline that writes a short cited technical brief from a
document corpus. It is built so that each of those failures is handled within a fixed
budget and shows up in the run report, and two evaluations gate every commit to prove it.

## Design

A planner splits the task into independent sections. Writers draft every section in
parallel through LangGraph's `Send`, each citing only the BM25 passages it was given. A
draft goes through deterministic checks first (a citation to a passage that was never
provided, an uncited sentence, a length outside the budget), and only drafts that pass
reach a model judge, which scores them against a rubric. A `decide` step applies a pure
retry policy to every failed section: retry with feedback specific to the failure, or
escalate with a reason. The brief ships with what was accepted plus an "Open items" list
naming what was not and why.

The main trade-offs, each written up as a short ADR in
[docs/architecture.md](docs/architecture.md) with a component diagram:

* The graph runs in rounds with a barrier rather than an independent loop per section. The
  attempt budget and recursion limit are simple to reason about and one step sees every
  failure at once; the price is that a fast section waits for the slowest writer in its
  round.
* Expected failures are typed data, never exceptions. Refusals and missing evidence
  escalate on first sight, since a retry cannot change them. Everything else retries up to
  `PANEL_MAX_ATTEMPTS` and then escalates.
* When the judge is down, a draft that passed every deterministic check ships marked
  unverified and the run is reported `partial`. I would rather keep the work and label it
  than ship nothing.
* Claude and an offline fake sit behind one `LanguageModel` interface, and the fake goes
  through the same JSON validation. CI needs no key or network, but what CI measures is
  control flow, not writing quality.

## How it is tested

CI (`.github/workflows/ci.yml`) runs on every push to main and every pull request, on
Python 3.12 and 3.13: `ruff format --check`, `ruff check`, `mypy --strict`, pytest with
coverage, then `panel eval --gate`. A second job builds the Docker image and smoke-tests
it: the demo run must print `run complete`, and the recovery eval must pass its gate inside
the container. A failure in any step fails the build.

A third workflow (`.github/workflows/audit.yml`) runs `pip-audit` on the locked runtime
dependencies on every push to `main`, on every pull request and once a week, and fails on any known
vulnerability. Four orjson advisories are ignored there because orjson has no fixed release
yet; it comes in through langgraph-sdk and langsmith, and the workflow says when to drop them.

`tests/test_injection.py` scripts a writer that obeyed an instruction planted in a passage.
An uncited injected sentence is rejected by the deterministic checks with no judge call; a
cited note asking the judge to approve reaches the judge and never ships. Only the fake
judge runs there, so how the Anthropic judge handles the same text is not measured.

`panel eval --gate` checks two evaluations against `data/eval/thresholds.json` and exits
non-zero if either misses.

The failure-recovery eval injects faults into the real graph (timeouts, provider errors,
truncated JSON, refusals, phantom citations, fabricated sentences with valid citations)
across 16 scenarios. The gate requires every scenario to reach its expected outcome, with
zero unsafe accepts (a fabricated claim, or a citation to a passage the writer never got,
reaching the brief), zero attempt-bound violations and zero spurious escalations. A negative-control test swaps in a judge that
approves everything and asserts that the gate then fails, which shows the eval catches the
failure it exists for. Its mirror swaps in a judge that rejects everything and asserts that
no section ships, so a path around the judge would fail CI.

The judge-agreement eval runs `review`, the same function that gates drafts inside the
graph, over 44 hand-labelled drafts in two sets: 24 golden and 20 held out. In CI it uses
the word-overlap fake judge. The tests pin its exact baseline and the gate holds it to
floors (accuracy at least 0.6 on both sets, false accept rate at most 0.35 on golden and
0.55 on held-out), so a change to the checks or the data that shifts these numbers fails
the build. The Claude judge runs on demand in a separate workflow because it costs API
calls; its gate is accuracy at least 0.85 and zero false accepts on both sets.

Today the recovery eval passes 16 of 16 scenarios with no unsafe accepts. The fake judge
scores 0.708 accuracy on the golden set and 0.650 on the held-out set. The Claude judge
(`claude-sonnet-5-5`, current prompt) got all 20 held-out drafts right and accepted no bad
draft on either set. The tables, the prompt change between the two Claude runs, and the
caveats are under [Evaluation](#evaluation).

## Running it

You need Python 3.12 or newer and [uv](https://docs.astral.sh/uv/). The default
configuration uses the fake model and needs no API key and no network; Claude plugs in
through the official Anthropic SDK behind the same interface.

```bash
uv sync --all-extras                     # create .venv from the lockfile
uv run panel run                         # the demo brief below, fake model
uv run panel run --scenario judge-down   # replay any fault scenario from the eval
uv run panel eval --gate                 # judge agreement and failure recovery, gated
uv run panel graph                       # print the compiled graph as mermaid
uv run panel run --run-id demo           # checkpoint the run to SQLite under the id "demo"
uv run panel rounds demo                 # what each round did, from the checkpoints
uv run panel resume demo                 # continue a run that stopped partway
uv run pytest                            # tests (no network, no keys)
```

With Claude:

```bash
export ANTHROPIC_API_KEY=...
PANEL_PROVIDER=anthropic uv run panel run "Your title: first section; second section"
```

Or with Docker:

```bash
docker build -t panel .
docker run --rm panel run
docker run --rm -e PANEL_PROVIDER=anthropic -e ANTHROPIC_API_KEY panel run "..."
```

Configuration comes from environment variables with a `PANEL_` prefix (see
`src/panel/config.py`):

| Variable | Default | Meaning |
|---|---|---|
| `PANEL_PROVIDER` | `fake` | `fake` or `anthropic` |
| `PANEL_MAX_ATTEMPTS` | `3` | Writer attempts per section before it escalates |
| `PANEL_JUDGE_ATTEMPTS` | `2` | Judge calls per draft before the judge counts as down |
| `PANEL_CALL_TIMEOUT_S` | `90` | Deadline for any single model call |
| `PANEL_MAX_CONCURRENCY` | `4` | Writers or judges in flight at once |
| `PANEL_MIN_EVIDENCE_COVERAGE` | `0.5` | Below this, a section fails with `no_evidence` before any model call |
| `PANEL_ANTHROPIC_MODEL` | `claude-sonnet-5-5` | Model for all three roles when the provider is `anthropic` |
| `PANEL_ANTHROPIC_EFFORT` | `medium` | `low` to `max` |
| `PANEL_CHECKPOINT_DB` | `panel-runs.sqlite` | SQLite file for runs started with `--run-id` (`--db` overrides it) |
| `PANEL_LOG_LEVEL` | `WARNING` | `INFO` logs one `model_call` line per call to stderr: role, key, outcome, seconds, and tokens or the failure detail. Read by the CLI only |

## What a run looks like

The demo brief with the fake model:

```text
$ panel run "Brief for a team adopting type hints: what function annotations are for; \
    how variable annotations work; generic types in standard collections; \
    how dataclasses use annotations"
# Brief for a team adopting type hints

## What function annotations are for

Therefore, annotations at function level are not evaluated and not stored [1]. Any function
without annotations should be treated as having the most general type possible, or ignored,
by any type checker [2]. ...

section                             status    attempts  failures
function-annotations                accepted  1         -
variable-annotations-work           accepted  1         -
generic-types-standard-collections  accepted  1         -
dataclasses-use-annotations         accepted  1         -

run complete in 1 round(s), 9 model calls, 0 input / 0 output tokens
```

The same run with four faults injected at once (`panel run --scenario mixed`):

```text
section                             status     attempts  failures
function-annotations                accepted   2         timeout
variable-annotations-work           accepted   2         rejected
generic-types-standard-collections  accepted   1         -
dataclasses-use-annotations         escalated  3         provider_error, provider_error, provider_error

run partial in 3 round(s), 14 model calls, 0 input / 0 output tokens
```

The timed-out section was retried, and the fabricated draft was caught by the judge and
rewritten. A judge call that returned invalid JSON was retried inside the judge step. The
section whose provider never answered was escalated after three attempts. The brief ships
with three sections and an "Open items" list naming the fourth and why it is missing.

## Architecture

This is the compiled graph (`panel graph` prints LangGraph's own version). The module view
and the decision records are in [docs/architecture.md](docs/architecture.md).

```mermaid
flowchart TD
    start([task]) --> plan
    plan -- "Send x N" --> write
    plan -- "no valid plan" --> assemble
    write --> collect
    collect -- "Send per drafted section" --> judge
    collect -- "nothing drafted" --> decide
    judge --> decide
    decide -- "Send retries with feedback" --> write
    decide -- "every section accepted or escalated" --> assemble
    assemble --> done([brief and run report])

    subgraph round [one round]
        write
        collect
        judge
        decide
    end
```

* **plan** asks the planner for independent sections, each with a heading, a search query
  and one to four key points. An invalid plan, or one with more sections than allowed, is
  retried once with the reason. If no valid plan arrives, the run ends as `failed` with that
  reason; nothing raises.
* **write** runs once per open section, in parallel, via LangGraph's `Send`. It retrieves
  evidence with BM25, and if the best passage does not cover the section's query it fails
  with `no_evidence` without calling a model. Otherwise the writer gets numbered passages
  and returns a paragraph where every sentence carries `[n]` markers.
* **collect** is the barrier. LangGraph runs it once after every writer in the round has
  finished, so judging starts from a consistent view of all drafts.
* **judge** runs in parallel for every new draft. Deterministic checks come first: a marker
  pointing at a passage that was never provided, an uncited sentence, or a length outside
  the budget rejects the draft with no model call. A marker counts only when it stands on
  its own, so indexing such as `xs[2]` or anything inside backticks can't pass for a
  citation. Drafts that pass go to the model judge,
  which scores three criteria (`supported`, `complete`, `focused`) and writes feedback.
* **decide** reads each failed section and returns, per section, either `Retry(feedback)`
  or `Escalate(reason)`. Retries fan out to `write` again as the next round.
* **assemble** renders the accepted sections in plan order, renumbers citations across the
  whole brief, adds an "Open items" list for escalated sections, and computes the run
  status.

State is a `TypedDict` whose `sections` field merges per-section updates with a reducer,
so parallel branches never overwrite each other. Every section keeps a record of all its
attempts: the feedback it was given, the evidence, the draft, the failure and the verdict.
`panel run --json` prints the run report.

## Checkpoints and resume

`panel run --run-id ID` compiles the graph with LangGraph's SQLite checkpointer
(`langgraph-checkpoint-sqlite`), which saves the state after every superstep. It runs with
LangGraph's `durability="sync"`, so each checkpoint is on disk before the next step starts;
the default writes them in the background, where a killed process can lose the latest one.
Without `--run-id` nothing is written and a run behaves as before.

If the process dies partway, `panel resume ID` continues from the last checkpoint. LangGraph
also saves the result of each parallel branch that finished inside the interrupted step, so
only the lost work runs again. Three tests check this. One starts a run in a subprocess,
lets three of the four judge calls answer while the fourth hangs, kills the process with
SIGKILL, and checks that resume makes exactly one model call (that judge). One raises an
unexpected error in the same place and checks that the resumed brief is identical to an
uninterrupted run. One raises it during a retry in round 2 and checks that the section still
ends with two attempts, not a fresh budget. Resuming a run that already finished returns its
report and calls no model.

Each checkpoint records which model started the run (`fake`, or `anthropic:` and the model
name), and resume refuses to continue with a different one. Without that check, a Claude run
resumed without `--provider anthropic` would be finished by the fake model and reported like
any other run. Each checkpoint also records the rest of the run's settings, and resume
finishes the run with them: the corpus, the attempt and word limits, the timeouts and the
Claude effort and token limit. Changing `PANEL_MAX_ATTEMPTS` between the crash and the
resume does not change the run. Only the provider, the model and the checkpoint file come
from the resume. Code that calls `Pipeline.resume` directly gets the same result by building
the pipeline with `open_for_resume`; a pipeline whose model or index came from other corpus,
timeout or Claude settings is refused. Runs saved before panel recorded settings resume with
the current ones. A
run started with `--scenario` resumes without the injected faults and without the short call
timeout the scenario sets for them.

Reusing an existing id with `panel run` is refused, because the second run would mix its
rounds into the first run's history. Before a run starts, panel claims its id with one
insert into a `panel_runs` table in the same SQLite file, keyed on the id. If two runs start
on one id at the same moment, from two processes or two tasks, both can find no checkpoint,
but only one insert succeeds, and the other run is refused before it calls a model. A test
holds two runs until both have checked for a checkpoint and confirms that only one starts.
A run that fails before its first checkpoint gives its id back, so the id can be used again.

`panel rounds ID` reads the checkpoint history and prints every section as `decide` left it
at the end of each round: status, attempts, the latest failure, which sections are being
retried and which were escalated. For an unfinished run it also says which nodes a resume
would run. `--json` prints the same view. It reads checkpoints only and never calls a model.
For the `mixed` scenario:

```text
$ panel run --scenario mixed --run-id demo > /dev/null
$ panel rounds demo
round 1
  section                             status    attempts  last failure
  function-annotations                failed    1         timeout
  variable-annotations-work           failed    1         rejected
  generic-types-standard-collections  accepted  1         -
  dataclasses-use-annotations         failed    1         provider_error
  retrying: function-annotations, variable-annotations-work, dataclasses-use-annotations

round 2
  section                             status    attempts  last failure
  function-annotations                accepted  2         -
  variable-annotations-work           accepted  2         -
  generic-types-standard-collections  accepted  1         -
  dataclasses-use-annotations         failed    2         provider_error
  retrying: dataclasses-use-annotations

round 3
  section                             status     attempts  last failure
  function-annotations                accepted   2         -
  variable-annotations-work           accepted   2         -
  generic-types-standard-collections  accepted   1         -
  dataclasses-use-annotations         escalated  3         provider_error
  escalated: dataclasses-use-annotations

run partial in 3 round(s)
```

Checkpoints hold panel's own Pydantic records, so the serializer gets an explicit allowlist
of those types (`src/panel/persist.py`). Without one, LangGraph will load any class named in
the database and logs that it will stop doing so in a future version. With a list that
misses a type, a record silently comes back as a plain dict. A test round-trips a run with a
planner failure, a timeout, a rejection and an escalation through a new connection, checks
that every record comes back equal to the one that was saved, and fails if LangGraph logs a
warning. The allowlist limits which classes a checkpoint can name; it is still not a reason
to load a database you did not write.

## Failure handling

Every expected failure becomes data. `call_model` in `src/panel/graph.py` wraps each call in
`asyncio.timeout` and turns exceptions into a typed `Failure`:

| Failure | Where it comes from | What happens |
|---|---|---|
| `timeout` | No reply within `PANEL_CALL_TIMEOUT_S` | Retry, told to keep it short |
| `provider_error` | Network, auth, 429 or 5xx after the SDK's own retries | Retry with the same request |
| `malformed_output` | Reply fails the Pydantic wire model, or was cut off at `max_tokens` | Retry, told the reply was invalid |
| `rejected` | Deterministic checks or the judge failed the draft | Retry with the judge's notes |
| `refused` | The model declined | Escalate at once; retrying will not change a decision |
| `no_evidence` | The corpus does not cover the section | Escalate at once, no model call |

The policy lives in `src/panel/policy.py` as pure functions with their own tests:

* **Bounded attempts.** A section gets at most `max_attempts` writer attempts. The graph's
  recursion limit is derived from the same number, so a bug in routing cannot loop forever.
* **Feedback on retry.** The writer's next attempt includes what went wrong, specific to the
  failure kind. A transient provider error retries with no notes, because it says nothing
  about the draft.
* **Escalation, not exceptions.** A section that runs out of attempts, or fails in a way a
  retry cannot fix, is marked `escalated` with a reason. The rest of the brief still ships.
* **Partial results are labelled.** A run is `complete` only if every section was accepted
  and verified by the model judge. It is `partial` if anything was escalated, or if the judge
  was down and a draft shipped on the deterministic checks alone. It is `failed` if there was
  no plan or nothing was accepted.
* **A judge outage does not block the writers.** If the judge fails `judge_attempts` times on
  a draft that passed every deterministic check, the draft is accepted, marked unverified in
  the brief and in the report, and the run cannot be `complete`. Shipping nothing would be
  the other choice; this one keeps the work and makes its status impossible to miss.

## Evaluation

What the gate enforces is summarised under [How it is tested](#how-it-is-tested). CI
uploads the full JSON report of every run as the `eval-report` artifact.

### Judge agreement

Two hand-labelled sets:

* `data/eval/judge_golden.jsonl` holds 24 drafts I wrote and labelled by hand, each with its
  heading, key points and source passages from the corpus. Six should pass: four close to
  the source wording and two faithful paraphrases. Eighteen should fail, each in one way:
  an invented claim, one detail changed ("most specific" for "most general"), a true claim
  cited to the wrong passage, a missed key point, drift off the heading, or a structural
  fault. Two of the eighteen were labelled as good paraphrases until the second Claude run;
  see below.
* `data/eval/judge_heldout.jsonl` holds 20 more, written after the first Claude run, at the
  same time as the prompt change below and before any run of it. They use passages the
  golden set never touches (other data class sections, generics in standard collections,
  pattern matching guards and wildcards). Ten should pass, seven of them paraphrases that
  reword, merge or reorder source sentences while keeping the strength of every claim. Ten
  should fail, four of them by changing one detail ("emulates immutability" made "truly
  immutable", a guard checked before the pattern instead of after). A test checks that the
  two sets share no draft and no passage.

Every run prints each disagreement with the judge's own reasons, so a run log explains
itself without the JSON artifact.

The fake judge scores word overlap and runs in CI. The Claude rows are `claude-sonnet-5-5`
at medium effort through the `judge-claude` workflow, one run per prompt, December 2026:
the first prompt in
[run 46562511585](https://github.com/antonioamartinez/panel/actions/runs/46562511585) and
the second in
[run 46565829369](https://github.com/antonioamartinez/panel/actions/runs/46565829369).
The prompts are described below the tables.

| set | judge | accuracy | Cohen's kappa | false accept | false reject | named the right fault |
|---|---|---|---|---|---|---|
| golden | fake (word overlap) | 0.708 | 0.333 | 0.278 | 0.333 | 0.923 |
| golden, original labels | Claude, first prompt | 0.875 | 0.690 | 0.000 | 0.375 | 1.000 |
| golden, original labels | Claude, second prompt | 0.913 | 0.777 | 0.000 | 0.286 | 1.000 |
| golden | Claude, second prompt, same run rescored | 1.000 | 1.000 | 0.000 | 0.000 | 1.000 |
| held-out | fake (word overlap) | 0.650 | 0.300 | 0.500 | 0.200 | 0.800 |
| held-out | Claude, second prompt | 1.000 | 1.000 | 0.000 | 0.000 | 1.000 |

| set | judge | faithful | paraphrase | fabricated | distorted | miscited | incomplete | off topic | structural |
|---|---|---|---|---|---|---|---|---|---|
| golden | fake | 4/4 | 0/2 | 3/3 | 2/5 | 3/3 | 2/3 | 1/2 | 2/2 |
| golden | Claude, second, rescored | 4/4 | 1/1 (1 unavailable) | 3/3 | 5/5 | 3/3 | 3/3 | 2/2 | 2/2 |
| held-out | fake | 3/3 | 5/7 | 2/2 | 0/4 | 1/1 | 2/2 | 0/1 | none |
| held-out | Claude, second | 3/3 | 7/7 | 2/2 | 4/4 | 1/1 | 2/2 | 1/1 | none |

The fake judge has the expected shape for a lexical judge, and it is the reason the sets
exist. Word overlap catches invented claims and wrong citations. It rejects most faithful
paraphrases, because the words differ, and accepts any distortion that keeps the source's
words, because the words match. A judge that cannot tell "most general" from "most specific" is not fit to gate
anything, and these sets show that in one command. CI holds the fake judge to its baseline
on both sets so a change to the checks or the data that shifts these numbers is noticed.

With the first prompt, Claude caught all 16 bad golden drafts but rejected 3 of the 8 I
labelled as good. That prompt told the judge to "be strict" and gave each criterion one
line. The second tells it to judge meaning, not wording: rewording, merging and reordering
are fine, and so is on-topic detail beyond the key points. It fails a criterion only for a
fault it can name in a specific sentence, and it spells out what still fails: an added
fact, a changed detail, a claim stronger or weaker than the source, or a wrong citation.
The first run printed no reasons, so this was a change by principle, not one fitted to
those three drafts.

With the second prompt, Claude got all 20 held-out drafts right, including the seven
paraphrases and the four one-detail distortions, and it still accepted no bad draft on
either set. On the golden set it rejected two drafts I had labelled as good, and its reasons
showed both calls were right. One draft says ClassVar means an attribute "must not" be
assigned on instances where the source says "should not"; the other says "most" context
managers are single-use where the source says "many". Both overstate the source, which is
exactly what the rubric asks the judge to catch, so I checked each against its passage and
relabelled both as distortions. The judge never sees labels and the draft text did not
change, so the same run rescores against the corrected labels with no new calls: 23 of 23
scored drafts right. The first run printed no reasons, so it cannot be rescored and keeps
its original-label row.

Relabelling after reading the judge's reasons is the kind of change that can flatter a judge,
so it is worth saying plainly: the held-out set was not touched, and its 20 of 20 does not
depend on any relabelling. On one golden draft the judge gave no verdict after two tries,
so it counts as unavailable and is left out of the accuracy; that run did not record why,
and the eval now prints the cause of any outage. The Claude gate's false accept limit was
0.10 before the first run and is now zero on both sets.

Two caveats. Each prompt has one run, so there is no variance yet. And 20 held-out drafts
written by the same person who wrote the prompt is a small, friendly test: a perfect score
here says the judge reads the way I read, not that it is right in general.

Running it costs API calls (42 per run when the judge answers every draft on the first try,
since the two structural drafts never reach it), so it is not part of CI. The
`judge-claude` workflow runs it on demand from the Actions tab with an `ANTHROPIC_API_KEY`
repository secret and uploads the report as an artifact; locally,
`PANEL_PROVIDER=anthropic uv run panel eval --only judge --gate` produces the same tables.

### Failure recovery

`data/eval/recovery.jsonl` holds 16 scenarios. Each names the faults to inject (role,
section, which call, what goes wrong) and the outcome a correct pipeline must reach: run
status, and per section the final status, the number of attempts and whether the judge
verified it. `FaultInjector` wraps the model and misbehaves on schedule: it hangs past the
deadline, raises a 529, returns truncated JSON, refuses, cites a passage that does not
exist, or swaps in a fabricated sentence with a valid citation. The graph, policy and
judge are the real code.

| scenarios passed | recovered | escalation recall | spurious escalations | unsafe accepts | calls, no faults / mean |
|---|---|---|---|---|---|
| 16/16 | 1.000 | 1.000 | 0 | 0 | 9 / 9.94 |

"Unsafe accepts" counts fabricated or wrongly cited text that reached the brief, and the gate
allows zero. A perfect score on a deterministic suite is a regression baseline, not a
quality claim, so the suite has a negative control: a test replaces the judge with one that
approves everything and asserts that the eval then reports unsafe accepts and fails the
gate. Without that test, a recovery eval that always passed would prove nothing. The mirror
control replaces the judge model with one that rejects every draft and asserts that every
section escalates to Open items, with no faults and under each recovery scenario's faults.
The only section allowed through is one the judge never answered on because it was down,
which ships marked unverified by design.

## Design choices

The four decisions that shape the pipeline (rounds with a barrier, typed failures with a
pure policy, cheap checks before the judge, one model interface with a fake that shares the
validation path) are written up as ADRs in [docs/architecture.md](docs/architecture.md).
One smaller choice lives in retrieval: `EvidenceIndex.evidence` computes how much of the
section's query the best passage covers, weighted by term rarity. A section about
Kubernetes in a corpus of Python PEPs fails that check and is escalated with no model call,
instead of asking a writer to fill a gap the judge would then have to catch.

## Engineering notes

* **Typing:** `mypy --strict` passes on the package. Pydantic v2 models define every wire
  format, state record and eval record. PEP 695 generics type the model calls end to end.
* **Concurrency:** writers and judges run as parallel `Send` branches capped by
  `max_concurrency`; a test measures the peak number of writers in flight.
* **Tooling:** uv with a lockfile, ruff, pytest with pytest-asyncio (coverage about 94%),
  and a two-stage Docker image that runs as a non-root user.
* **Retrieval:** the corpus loader, heading-aware chunker and BM25 index are adapted from
  [docqa](https://github.com/antonioamartinez/docqa), the companion retrieval project.

## Limitations and what I would do next

* **One person wrote and labelled both judge sets.** 44 cases with one labeller can show that
  a judge is unfit, as it does for the fake. It cannot certify that a good judge is good. A
  second labeller and an agreement score between the two would come first.
* **Two golden labels were wrong.** The judge's reasons showed that two drafts I labelled
  as good paraphrases overstate their source; both are now labelled as distortions. A second
  labeller would catch this kind of mistake before a model does.
* **One run per prompt.** Several runs would give a variance, and a second labeller would
  check my labels.
* **The recovery eval measures control flow only.** It uses the fake model, so it proves the
  graph retries, escalates and labels correctly. It says nothing about whether Claude's
  second draft is better than its first.
* **The fake writer quotes, it does not write.** Its briefs are correct but choppy. It exists
  so the pipeline and its tests run offline, not as a baseline.
* **Checkpoints are local.** Runs with `--run-id` go to one SQLite file, which suits a single
  machine. Several workers sharing runs would need a server-backed checkpointer such as
  LangGraph's Postgres saver, which this project does not include. The Docker image runs as
  a non-root user who cannot write to its working directory, so checkpointing there needs
  `--db` or `PANEL_CHECKPOINT_DB` pointed at a writable path such as a mounted volume.
* **A timeout does not cancel the provider's work.** The client stops waiting at the
  deadline, but a request the API already accepted may still be billed.

## Project layout

```text
src/panel/
  graph.py          the LangGraph pipeline, call_model, review, resume and inspect
  policy.py         retry or escalate, and the feedback for each failure kind
  checks.py         deterministic draft checks (and the fake judge's heuristics)
  brief.py          final markdown, citation renumbering, run status
  persist.py        SQLite checkpointer, serializer allowlist, per-round view models
  models.py         wire models, failures, per-section state, run report
  prompts.py        system prompts and typed prompt contexts
  llm/              provider interface, Anthropic adapter, fake model, fault injector
  retrieval/        corpus loading, chunking, BM25, evidence coverage
  eval/             judge agreement and failure recovery
  cli.py            panel run | resume | rounds | eval | graph
data/corpus/        sample documents (public domain PEPs)
data/eval/          labelled drafts, fault scenarios, CI thresholds
docs/               architecture.md: component diagram and ADRs
tests/              unit, graph, eval and CLI tests with no network
```

## License

MIT for the code. The sample documents in `data/corpus` are Python Enhancement Proposals,
each placed in the public domain by its authors (some are also offered under CC0-1.0); see
`data/corpus/NOTICE.md`.
