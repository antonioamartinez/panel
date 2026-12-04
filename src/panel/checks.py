"""Deterministic draft checks, plus the lexical heuristics the fake judge uses.

`structural_issues` runs on every draft before any model judge sees it. It catches what code
can catch for certain (a citation to a passage that was never provided, an uncited sentence,
a length outside the budget), so those failures never cost a judge call.

The `support`, `covers` and `on_topic` heuristics only back the deterministic fake judge. They
are lexical, which is exactly why the judge-agreement eval exists: it measures where word
overlap and a human disagree.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence

from panel.models import DraftOutput, Issue, Subtask
from panel.text import split_sentences, tokenize, word_count

_CODE_SPAN_RE = re.compile(r"`[^`\n]*`")
# A citation is a run of [n] markers that is not glued to the word before it. Indexing such as
# xs[2] or items[0] is code, not a citation, so it must not satisfy the "every sentence is
# cited" check or be renumbered as a source.
_MARKER_RUN_RE = re.compile(r"(?<![\w\])])(?:\[\d+\])+")
_NUMBER_RE = re.compile(r"\[(\d+)\]")


def _marker_runs(text: str) -> list[tuple[int, int]]:
    # Blank out inline code so a marker-shaped index inside backticks never counts.
    masked = _CODE_SPAN_RE.sub(lambda m: " " * len(m.group()), text)
    return [m.span() for m in _MARKER_RUN_RE.finditer(masked)]


def replace_markers(text: str, replace: Callable[[int], str]) -> str:
    """Rewrites each citation marker with `replace(n)`, leaving code-like brackets alone."""
    out: list[str] = []
    last = 0
    for start, end in _marker_runs(text):
        out.append(text[last:start])
        out.extend(replace(int(n)) for n in _NUMBER_RE.findall(text[start:end]))
        last = end
    out.append(text[last:])
    return "".join(out)


def strip_markers(text: str) -> str:
    return " ".join(replace_markers(text, lambda _: "").split())


def markers(text: str) -> list[int]:
    return [
        int(n) for start, end in _marker_runs(text) for n in _NUMBER_RE.findall(text[start:end])
    ]


def draft_sentences(body: str) -> list[str]:
    return split_sentences(body)


def structural_issues(
    draft: DraftOutput, n_passages: int, *, min_words: int, max_words: int
) -> list[Issue]:
    issues: list[Issue] = []
    body = draft.body.strip()
    if not body:
        return [Issue(criterion="cited", detail="the draft is empty")]
    for n in sorted(set(markers(body))):
        if not 1 <= n <= n_passages:
            issues.append(
                Issue(
                    criterion="cited",
                    detail=f"cites [{n}] but only passages 1 to {n_passages} were provided",
                )
            )
    for i, sentence in enumerate(draft_sentences(body), start=1):
        if not markers(sentence):
            issues.append(
                Issue(criterion="cited", detail=f"sentence {i} has no citation: {sentence[:80]!r}")
            )
    words = word_count(strip_markers(body))
    if not min_words <= words <= max_words:
        issues.append(
            Issue(
                criterion="length",
                detail=f"{words} words; the section must be {min_words} to {max_words} words",
            )
        )
    return issues


# ---- lexical heuristics (fake judge only) ---------------------------------------------


def support(sentence: str, passage: str) -> float:
    """Share of the sentence's content terms that appear in the passage it cites."""
    terms = set(tokenize(strip_markers(sentence)))
    if not terms:
        return 1.0
    return len(terms & set(tokenize(passage))) / len(terms)


def covers(point: str, body: str) -> float:
    terms = set(tokenize(point))
    if not terms:
        return 1.0
    return len(terms & set(tokenize(strip_markers(body)))) / len(terms)


def on_topic(sentence: str, subtask: Subtask) -> bool:
    topic = set(tokenize(" ".join([subtask.title, subtask.query, *subtask.key_points])))
    return bool(topic & set(tokenize(strip_markers(sentence))))


def weakest_support(body: str, passages: Sequence[str]) -> tuple[float, str]:
    """The lowest support score over all (sentence, cited passage) pairs, and its sentence."""
    worst = (1.0, "")
    for sentence in draft_sentences(body):
        cited = [n for n in markers(sentence) if 1 <= n <= len(passages)]
        if not cited:
            continue
        score = max(support(sentence, passages[n - 1]) for n in cited)
        if score < worst[0]:
            worst = (score, sentence)
    return worst
