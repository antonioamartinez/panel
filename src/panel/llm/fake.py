"""A deterministic stand-in for Claude, and a wrapper that injects failures into any model.

`FakeModel` is a test double, not a baseline worth comparing against: the planner splits the
task on semicolons, the writer quotes the best matching sentences, and the judge scores word
overlap. It exists so the graph, the retry logic and the evaluation run in CI with no API
key, no network and identical results on every run.

`FaultInjector` wraps a model and makes chosen calls time out, error, refuse, return broken
JSON or return a bad draft. The failure-recovery eval is built on it.
"""

from __future__ import annotations

import asyncio
import re
from collections import Counter
from enum import StrEnum
from typing import Literal, cast

from pydantic import BaseModel

from panel.checks import covers, draft_sentences, markers, on_topic, weakest_support
from panel.llm.base import (
    LanguageModel,
    ModelCall,
    ModelReply,
    ProviderError,
    RefusedError,
    Role,
    parse_output,
)
from panel.models import (
    CriterionResult,
    DraftOutput,
    JudgeOutput,
    PlanOutput,
    Subtask,
)
from panel.prompts import JudgeContext, PlanContext, WriteContext
from panel.text import STOPWORDS, split_sentences, tokenize, word_count

SUPPORT_MIN = 0.6
COVER_MIN = 0.5
_TERMINAL_RE = re.compile(r"([.!?])$")


class FakeModel:
    name = "fake"

    async def complete[T: BaseModel](self, call: ModelCall[T]) -> ModelReply[T]:
        ctx = call.context
        value: BaseModel
        if isinstance(ctx, PlanContext):
            value = plan(ctx)
        elif isinstance(ctx, WriteContext):
            value = write(ctx)
        elif isinstance(ctx, JudgeContext):
            value = judge(ctx)
        else:  # pragma: no cover - programming error
            raise TypeError(f"FakeModel has no behaviour for {type(ctx).__name__}")
        # Round-trip through JSON so the fake exercises the same validation path as Claude.
        return ModelReply(value=parse_output(call.output, value.model_dump_json()))


# ---- planner ---------------------------------------------------------------------------


def _slug(text: str, taken: set[str]) -> str:
    words = [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS][:4]
    base = "-".join(words or ["section"])
    slug, n = base, 2
    while slug in taken:
        slug, n = f"{base}-{n}", n + 1
    taken.add(slug)
    return slug


def plan(ctx: PlanContext) -> PlanOutput:
    """'Title: point one; point two' becomes one section per point."""
    head, sep, rest = ctx.task.partition(":")
    title, body = (head.strip(), rest) if sep else ("Brief", ctx.task)
    clauses = [c.strip(" .") for c in re.split(r"[;\n]", body) if c.strip(" .")]
    taken: set[str] = set()
    subtasks = [
        Subtask(
            id=_slug(clause, taken),
            title=clause[0].upper() + clause[1:],
            query=clause,
            key_points=[clause],
        )
        for clause in clauses[: ctx.max_subtasks]
    ]
    return PlanOutput(title=title, subtasks=subtasks)


# ---- writer ----------------------------------------------------------------------------


def _quotable(sentence: str) -> bool:
    n = word_count(sentence)
    code_like = sentence.count("=") + sentence.count("(") + sentence.count(":") > 3
    return 6 <= n <= 45 and not code_like and _TERMINAL_RE.search(sentence) is not None


def _cite(sentence: str, n: int) -> str:
    return _TERMINAL_RE.sub(rf" [{n}]\1", sentence)


def write(ctx: WriteContext) -> DraftOutput:
    """Quote the sentences that best match the subtask, each with its citation."""
    wanted = set(tokenize(" ".join([ctx.subtask.query, *ctx.subtask.key_points])))
    scored: list[tuple[float, int, int, str]] = []
    for p in ctx.passages:
        for i, sentence in enumerate(split_sentences(p.text)):
            if not _quotable(sentence):
                continue
            terms = set(tokenize(sentence))
            score = len(terms & wanted) / (len(terms) ** 0.5 or 1.0)
            if score > 0:
                scored.append((score, p.number, i, sentence))
    scored.sort(key=lambda s: (-s[0], s[1], s[2]))
    picked: list[tuple[int, int, str]] = []
    total = 0
    for _, number, i, sentence in scored:
        n = word_count(sentence)
        if total + n > ctx.max_words:
            continue
        picked.append((number, i, sentence))
        total += n
        if total >= ctx.min_words and len(picked) >= 2:
            break
    picked.sort()
    return DraftOutput(body=" ".join(_cite(s, n) for n, _, s in picked))


# ---- judge -----------------------------------------------------------------------------


def judge(ctx: JudgeContext) -> JudgeOutput:
    body = ctx.draft.body
    texts = [p.text for p in ctx.passages]

    worst, sentence = weakest_support(body, texts)
    supported = CriterionResult(
        criterion="supported",
        passed=worst >= SUPPORT_MIN,
        note=f"weakest support {worst:.2f}: {sentence[:80]!r}" if worst < SUPPORT_MIN else "",
    )

    missing = [p for p in ctx.subtask.key_points if covers(p, body) < COVER_MIN]
    complete = CriterionResult(
        criterion="complete",
        passed=not missing,
        note=f"does not cover: {'; '.join(missing)}" if missing else "",
    )

    sentences = draft_sentences(body)
    off = [s for s in sentences if not on_topic(s, ctx.subtask)]
    focused = CriterionResult(
        criterion="focused",
        passed=len(off) <= len(sentences) / 2,
        note=f"{len(off)} of {len(sentences)} sentences are off topic" if off else "",
    )

    results = [supported, complete, focused]
    feedback = " ".join(r.note for r in results if not r.passed)
    return JudgeOutput(results=results, feedback=feedback)


# ---- fault injection -------------------------------------------------------------------


class FaultKind(StrEnum):
    TIMEOUT = "timeout"
    PROVIDER_ERROR = "provider_error"
    MALFORMED = "malformed"
    REFUSAL = "refusal"
    BAD_CITATION = "bad_citation"  # writer only: cites a passage it was never given
    UNSUPPORTED_CLAIM = "unsupported_claim"  # writer only: a fabricated sentence, cited


class Fault(BaseModel):
    role: Role
    key: str = "*"  # "plan", a subtask id, or "*" for any
    calls: list[int] | Literal["always"]  # 1-based call numbers for (role, key)
    kind: FaultKind


FABRICATED = (
    "This behaviour was removed in Python 2.4 after a vote of the steering council in Geneva"
)


class FaultInjector:
    """Wraps any `LanguageModel`; counts calls per (role, key) and misbehaves on schedule."""

    def __init__(self, inner: LanguageModel, faults: list[Fault]) -> None:
        self.inner = inner
        self.faults = faults
        self.name = f"{inner.name}+faults"
        self._calls: Counter[tuple[str, str]] = Counter()

    def _match(self, role: Role, key: str, n: int) -> Fault | None:
        for f in self.faults:
            if f.role == role and f.key in ("*", key) and (f.calls == "always" or n in f.calls):
                return f
        return None

    async def complete[T: BaseModel](self, call: ModelCall[T]) -> ModelReply[T]:
        self._calls[(call.role, call.key)] += 1
        fault = self._match(call.role, call.key, self._calls[(call.role, call.key)])
        if fault is None:
            return await self.inner.complete(call)
        match fault.kind:
            case FaultKind.TIMEOUT:
                await asyncio.sleep(3600)  # the caller's deadline cancels this
                raise AssertionError("unreachable")  # pragma: no cover
            case FaultKind.PROVIDER_ERROR:
                raise ProviderError(f"{call.role}: HTTP 529: overloaded (injected)")
            case FaultKind.REFUSAL:
                raise RefusedError(f"{call.role}: the model declined the request (injected)")
            case FaultKind.MALFORMED:
                return ModelReply(value=parse_output(call.output, '{"body": "unterminated'))
            case FaultKind.BAD_CITATION | FaultKind.UNSUPPORTED_CLAIM:
                reply = await self.inner.complete(call)
                if not isinstance(reply.value, DraftOutput):
                    raise TypeError(f"{fault.kind} only applies to the writer")
                return ModelReply(value=cast(T, _corrupt(reply.value, fault.kind)))


def _corrupt(draft: DraftOutput, kind: FaultKind) -> DraftOutput:
    sentences = draft_sentences(draft.body)
    if kind is FaultKind.BAD_CITATION:
        top = max(markers(draft.body), default=0)
        return DraftOutput(body=f"{draft.body} It also applies to nested scopes [{top + 7}].")
    # Swap the second sentence for a fabricated claim that keeps a valid citation, so only
    # a judge that reads the passage can catch it.
    fabricated = f"{FABRICATED} [1]."
    if len(sentences) >= 2:
        sentences[1] = fabricated
    else:
        sentences.append(fabricated)
    return DraftOutput(body=" ".join(sentences))
