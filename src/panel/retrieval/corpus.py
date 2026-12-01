"""Load documents from disk and split them into heading-aware, overlapping chunks.

Design notes
------------
* Chunks never cross a section boundary, so a citation always points at one topic.
* Each chunk records its document title and section heading. Retrieval indexes those
  alongside the body (see `Chunk.index_text`), which helps short chunks that never repeat
  the topic name ("Use 4 spaces..." still matches a question about indentation).
* Overlap is measured in whole sentences, not raw words, so an extracted sentence is never
  a fragment that starts mid-thought.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

from panel.retrieval.models import Chunk, Document
from panel.text import split_sentences, word_count

SUPPORTED_SUFFIXES = (".rst", ".md", ".txt")
SKIPPED_SECTIONS = frozenset({"copyright", "references", "footnotes", "acknowledgements"})

_ADORNMENT_RE = re.compile(r"^([=\-~^\"'`#*+])\1{2,}\s*$")
_RST_LINK_RE = re.compile(r"`([^`<]+?)\s*<[^>]+>`_{1,2}")
_RST_ROLE_RE = re.compile(r":(\w+):`([^`]+)`")
_MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")
_FIELD_RE = re.compile(r"^\s+:[\w-]+:(\s|$)")


@dataclass
class _Section:
    heading: str
    lines: list[str] = field(default_factory=list)


def load_corpus(directory: Path) -> list[Document]:
    """Read every supported file in `directory` (non-recursive), sorted for determinism."""
    if not directory.is_dir():
        raise FileNotFoundError(f"corpus directory not found: {directory}")
    docs: list[Document] = []
    for path in sorted(directory.iterdir()):
        if path.suffix not in SUPPORTED_SUFFIXES or path.name.upper().startswith("NOTICE"):
            continue
        raw = path.read_text(encoding="utf-8")
        title, body = _split_header(raw, default_title=path.stem)
        docs.append(Document(id=path.stem, title=title, path=str(path), text=body))
    return docs


def _split_header(raw: str, *, default_title: str) -> tuple[str, str]:
    """PEP-style files open with 'Key: value' lines. Pull out the title, drop the rest."""
    lines = raw.splitlines()
    if not lines or not re.match(r"^[A-Z][\w-]*:\s", lines[0]):
        first_md = next((m for line in lines if (m := _MD_HEADING_RE.match(line))), None)
        return (first_md.group(2).strip() if first_md else default_title), raw
    title = default_title
    i = 0
    while i < len(lines) and lines[i].strip():
        if lines[i].startswith("Title:"):
            title = lines[i].removeprefix("Title:").strip()
        i += 1
    return title, "\n".join(lines[i:])


def _clean_inline(text: str) -> str:
    text = _RST_LINK_RE.sub(r"\1", text)
    text = _RST_ROLE_RE.sub(
        lambda m: f"PEP {m.group(2)}" if m.group(1) == "pep" else m.group(2), text
    )
    text = text.replace("``", "").replace("**", "")
    text = re.sub(r"::\s*$", ":", text)
    return text


def _sections(body: str) -> Iterator[_Section]:
    """Yield sections for both reStructuredText (underlined) and Markdown (#) headings."""
    lines = body.splitlines()
    current = _Section(heading="Introduction")
    i = 0
    while i < len(lines):
        line = lines[i]
        nxt = lines[i + 1] if i + 1 < len(lines) else ""
        md = _MD_HEADING_RE.match(line)
        is_rst_heading = (
            line.strip()
            and not line.startswith((" ", "\t"))
            and _ADORNMENT_RE.match(nxt)
            and len(nxt.strip()) >= len(line.strip())
        )
        if md or is_rst_heading:
            yield current
            heading = md.group(2) if md else line
            current = _Section(heading=_clean_inline(heading.strip()))
            i += 1 if md else 2
            continue
        if _ADORNMENT_RE.match(line) or line.startswith("..") or _FIELD_RE.match(line):
            i += 1  # adornments, directives and their options, comments, footnote targets
            continue
        current.lines.append(line)
        i += 1
    yield current


def _paragraphs(lines: Iterable[str]) -> list[str]:
    paras: list[str] = []
    buf: list[str] = []
    for line in lines:
        if line.strip():
            buf.append(line.strip())
        elif buf:
            paras.append(_clean_inline(" ".join(buf)))
            buf = []
    if buf:
        paras.append(_clean_inline(" ".join(buf)))
    return [p for p in paras if p]


def _units(paragraph: str, max_words: int) -> list[str]:
    """Break a paragraph into pieces no longer than max_words, preferring sentence ends."""
    if word_count(paragraph) <= max_words:
        return [paragraph]
    units: list[str] = []
    buf: list[str] = []
    for sentence in split_sentences(paragraph):
        words = sentence.split()
        while len(words) > max_words:  # a single run-on "sentence", such as a code listing
            units.append(" ".join(words[:max_words]))
            words = words[max_words:]
        sentence = " ".join(words)
        if buf and word_count(" ".join([*buf, sentence])) > max_words:
            units.append(" ".join(buf))
            buf = []
        buf.append(sentence)
    if buf:
        units.append(" ".join(buf))
    return units


def _tail_sentences(text: str, max_words: int) -> str:
    """The trailing whole sentences of `text` that fit in max_words (possibly empty)."""
    picked: list[str] = []
    total = 0
    for sentence in reversed(split_sentences(text)):
        n = word_count(sentence)
        if total + n > max_words:
            break
        picked.insert(0, sentence)
        total += n
    return " ".join(picked)


def chunk_document(doc: Document, *, max_words: int = 160, overlap_words: int = 30) -> list[Chunk]:
    chunks: list[Chunk] = []
    for section in _sections(doc.text):
        if section.heading.strip().lower() in SKIPPED_SECTIONS:
            continue
        # Leave room for the carried-over sentences, or overlap would never fit.
        unit_budget = max(max_words - overlap_words, max_words // 2)
        units = [u for p in _paragraphs(section.lines) for u in _units(p, unit_budget)]
        buf: list[str] = []
        carried = ""
        for unit in units:
            candidate = " ".join([*buf, unit])
            if buf and word_count(candidate) > max_words:
                chunks.append(_make_chunk(doc, section.heading, buf, len(chunks)))
                carried = _tail_sentences(buf[-1], overlap_words) if overlap_words else ""
                fits = word_count(f"{carried} {unit}") <= max_words
                buf = [carried] if carried and carried != buf[-1] and fits else []
            buf.append(unit)
        if buf and not (len(buf) == 1 and buf[0] == carried):
            chunks.append(_make_chunk(doc, section.heading, buf, len(chunks)))
    return chunks


def _make_chunk(doc: Document, section: str, parts: list[str], ordinal: int) -> Chunk:
    return Chunk(
        id=f"{doc.id}#{ordinal}",
        doc_id=doc.id,
        title=doc.title,
        section=section,
        text=" ".join(parts),
    )


def chunk_corpus(
    docs: Iterable[Document], *, max_words: int = 160, overlap_words: int = 30
) -> list[Chunk]:
    return [
        c for d in docs for c in chunk_document(d, max_words=max_words, overlap_words=overlap_words)
    ]
