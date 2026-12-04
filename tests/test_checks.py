from __future__ import annotations

from panel.brief import render_markdown
from panel.checks import markers, strip_markers, structural_issues, support, weakest_support
from panel.models import Attempt, DraftOutput, SectionRecord, SectionStatus, Subtask
from panel.retrieval import Chunk

PASSAGES = [
    "Functions with the decorator should be treated as having no annotations.",
    "A type checker is expected to check the body of a checked function.",
]
GOOD = (
    "Functions with the decorator should be treated as having no annotations [1]. "
    "A type checker is expected to check the body of a checked function [2]."
)


def issues(body: str, n: int = 2, lo: int = 5, hi: int = 60) -> list[str]:
    return [
        i.detail for i in structural_issues(DraftOutput(body=body), n, min_words=lo, max_words=hi)
    ]


def test_markers_and_stripping() -> None:
    assert markers("a [1] b [12].") == [1, 12]
    assert strip_markers("a [1] b [2].") == "a b ."


def test_adjacent_markers_both_count() -> None:
    assert markers("a claim [1][2].") == [1, 2]


def test_indexing_and_code_spans_are_not_citations() -> None:
    text = "Read it with items[0] or `xs[3]`, then f()[4] [1]."
    assert markers(text) == [1]
    assert strip_markers(text) == "Read it with items[0] or `xs[3]`, then f()[4] ."


def test_a_sentence_cited_only_by_indexing_is_uncited() -> None:
    body = (
        "Index the first element with items[0] to read it [1]. "
        "Indexing a list as xs[2] returns the third element, which no passage says."
    )
    assert any("sentence 2 has no citation" in d for d in issues(body))


def test_a_code_span_index_does_not_cite_a_missing_passage() -> None:
    assert not any("cites" in d for d in issues(GOOD + " Use `rows[7]` to read row eight [1]."))


def test_a_well_cited_draft_has_no_structural_issues() -> None:
    assert issues(GOOD) == []


def test_citation_to_a_missing_passage() -> None:
    assert any("cites [3]" in d for d in issues(GOOD + " Something else entirely here [3]."))


def test_uncited_sentence() -> None:
    assert any("sentence 2 has no citation" in d for d in issues(GOOD.replace(" [2]", "")))


def test_length_budget_counts_words_without_markers() -> None:
    assert any("words" in d for d in issues(GOOD, lo=100))
    assert any("words" in d for d in issues(GOOD, hi=10))


def test_empty_draft() -> None:
    assert issues("   ") == ["the draft is empty"]


def test_support_is_measured_against_the_cited_passage() -> None:
    assert support("checked function body [2].", PASSAGES[1]) == 1.0
    worst, sentence = weakest_support(GOOD.replace("[2]", "[1]"), PASSAGES)
    assert worst < 0.6
    assert sentence.startswith("A type checker")


def test_the_brief_renumbers_citations_but_not_indexing() -> None:
    chunk = Chunk(id="c1", doc_id="d", title="Lists", section="Indexing", text="items[0] is first.")
    record = SectionRecord(
        subtask=Subtask(id="lists", title="Lists", query="list indexing", key_points=["indexing"]),
        status=SectionStatus.ACCEPTED,
        attempts=[
            Attempt(
                number=1,
                evidence=[chunk, chunk.model_copy(update={"id": "c2"})],
                draft=DraftOutput(body="Read the first item with items[0] [2]."),
            )
        ],
    )
    assert "Read the first item with items[0] [1]." in render_markdown("Brief", [record])
