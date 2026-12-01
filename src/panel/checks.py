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
from collections.abc import Sequence

from panel.models import DraftOutput, Issue, Subtask
from panel.text import split_sentences, tokenize, word_count

MARKER_RE = re.compile(r"\[(\d+)\]")


def strip_markers(text: str) -> str:
    return " ".join(MARKER_RE.sub("", text).split())


def markers(text: str) -> list[int]:
    return [int(m) for m in MARKER_RE.findall(text)]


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
