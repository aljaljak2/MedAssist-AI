"""Section-aware, sentence-packing chunker for scientific and clinical documents.

Design:
- Section headings are detected from a whitelist of canonical scientific section names
  (free-form heading detection on PDFs picks up table cells and affiliations).
- Chunks never cross a section boundary, so a "Conclusions" or "Recommendations" passage is not
  merged with unrelated text.
- Text is packed sentence by sentence up to ``chunk_size`` tokens with ``overlap`` tokens of
  trailing sentences repeated in the next chunk; sentences are never cut unless one sentence
  alone exceeds the budget (e.g. flattened tables).
- Every chunk records the pages it spans so citations can point to exact pages.
"""

import re
from dataclasses import dataclass

from app.ingestion.pdf_parser import PageText

SECTION_ALIASES: dict[str, str] = {
    "abstract": "Abstract",
    "summary": "Abstract",
    "introduction": "Introduction",
    "background": "Introduction",
    "methods": "Methods",
    "method": "Methods",
    "materials and methods": "Methods",
    "research design and methods": "Methods",
    "search strategy methods": "Methods",
    "search strategy": "Methods",
    "study selection": "Methods",
    "data extraction": "Methods",
    "statistical analysis": "Methods",
    "data synthesis and analysis": "Methods",
    "eligibility criteria": "Methods",
    "results": "Results",
    "search results": "Results",
    "findings": "Results",
    "discussion": "Discussion",
    "limitations": "Limitations",
    "strengths and limitations": "Limitations",
    "study limitations": "Limitations",
    "conclusion": "Conclusions",
    "conclusions": "Conclusions",
    "recommendations": "Recommendations",
    "recommendation": "Recommendations",
    "clinical recommendations": "Recommendations",
    "executive summary": "Executive summary",
    "research gaps": "Research gaps",
    "future directions": "Future directions",
}
_HEADING = re.compile(r"^\s*(?:\d+(?:\.\d+)*\.?\s+)?([A-Za-z][A-Za-z \-]{2,40}?)\s*:?\s*$")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])")
# Abbreviations after which a period does not end a sentence.
_ABBREVIATIONS = ("et al.", "e.g.", "i.e.", "vs.", "Fig.", "Figs.", "Ref.", "approx.", "No.")
DEFAULT_SECTION = "Body"


@dataclass(frozen=True)
class Chunk:
    index: int
    text: str
    section: str
    page_start: int
    page_end: int
    token_count: int

    @property
    def pages(self) -> list[int]:
        return list(range(self.page_start, self.page_end + 1))


@dataclass(frozen=True)
class _Sentence:
    text: str
    page: int
    section: str
    tokens: int


def estimate_tokens(text: str) -> int:
    """Cheap, model-agnostic token estimate (~1.3 tokens per word for English biomedical text)."""
    return max(1, round(len(text.split()) * 1.3))


def detect_section(line: str) -> str | None:
    match = _HEADING.match(line)
    if not match:
        return None
    return SECTION_ALIASES.get(match.group(1).strip().lower())


def split_sentences(text: str) -> list[str]:
    protected = text
    for abbr in _ABBREVIATIONS:
        protected = protected.replace(abbr, abbr.replace(".", "<DOT>"))
    parts = _SENTENCE_END.split(protected)
    return [p.replace("<DOT>", ".").strip() for p in parts if p.strip()]


def _segments(pages: list[PageText]) -> list[_Sentence]:
    """Turn pages into a flat stream of sentences annotated with page and section."""
    sentences: list[_Sentence] = []

    def flush(buffer: list[str], section: str, page_number: int) -> None:
        for sentence in split_sentences(" ".join(buffer)):
            sentences.append(_Sentence(sentence, page_number, section, estimate_tokens(sentence)))
        buffer.clear()

    section = DEFAULT_SECTION
    for page in pages:
        buffer: list[str] = []
        for line in page.text.splitlines():
            heading = detect_section(line)
            if heading:
                flush(buffer, section, page.number)
                section = heading
            elif line.strip():
                buffer.append(line.strip())
        flush(buffer, section, page.number)
    return sentences


def _split_long(sentence: _Sentence, max_tokens: int) -> list[_Sentence]:
    words = sentence.text.split()
    step = max(1, int(max_tokens / 1.3))
    return [
        _Sentence(" ".join(words[i : i + step]), sentence.page, sentence.section, max_tokens)
        for i in range(0, len(words), step)
    ]


def chunk_pages(
    pages: list[PageText], chunk_size: int = 350, overlap: int = 50, min_tokens: int = 25
) -> list[Chunk]:
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    stream: list[_Sentence] = []
    for s in _segments(pages):
        stream.extend(_split_long(s, chunk_size) if s.tokens > chunk_size else [s])

    chunks: list[Chunk] = []
    current: list[_Sentence] = []

    def emit() -> None:
        if not current:
            return
        tokens = sum(s.tokens for s in current)
        if tokens < min_tokens and chunks and chunks[-1].section == current[0].section:
            # Fold a tiny tail into the previous chunk of the same section.
            prev = chunks.pop()
            chunks.append(
                Chunk(
                    index=prev.index,
                    text=f"{prev.text} {' '.join(s.text for s in current)}",
                    section=prev.section,
                    page_start=prev.page_start,
                    page_end=current[-1].page,
                    token_count=prev.token_count + tokens,
                )
            )
            return
        chunks.append(
            Chunk(
                index=len(chunks),
                text=" ".join(s.text for s in current),
                section=current[0].section,
                page_start=current[0].page,
                page_end=current[-1].page,
                token_count=tokens,
            )
        )

    for sentence in stream:
        section_changed = current and sentence.section != current[0].section
        too_big = current and sum(s.tokens for s in current) + sentence.tokens > chunk_size
        if section_changed:
            emit()
            current = []
        elif too_big:
            emit()
            # Carry trailing sentences as overlap.
            carried: list[_Sentence] = []
            for prev in reversed(current):
                if sum(s.tokens for s in carried) + prev.tokens > overlap:
                    break
                carried.insert(0, prev)
            current = carried
        current.append(sentence)
    emit()
    return _relabel_unstructured(chunks)


def _relabel_unstructured(chunks: list[Chunk]) -> list[Chunk]:
    """Narrative reviews use topical headings that are not in the whitelist, so everything after
    'Introduction' would be mislabelled as introduction. Without any IMRaD section after it,
    label those chunks as generic body text instead."""
    if any(c.section in {"Methods", "Results", "Discussion"} for c in chunks):
        return chunks
    return [
        Chunk(c.index, c.text, DEFAULT_SECTION, c.page_start, c.page_end, c.token_count)
        if c.section == "Introduction"
        else c
        for c in chunks
    ]
