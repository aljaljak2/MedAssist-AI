"""Text normalization for scientific PDFs: headers/footers, hyphenation, reference lists."""

import re
import unicodedata
from collections import Counter

from app.ingestion.pdf_parser import PageText

# A line is a running header/footer if it repeats (digits ignored) on at least this share of pages.
REPEATED_LINE_PAGE_SHARE = 0.4
REFERENCES_HEADING = re.compile(
    r"^\s*(\d+\.?\s*)?(references|bibliography|literature cited)\s*$", re.IGNORECASE
)
_HYPHEN_BREAK = re.compile(r"(\w)-\n(\w)")
_DIGITS = re.compile(r"\d+")


def _line_key(line: str) -> str:
    """Key for detecting repeated lines: page numbers and years differ across pages."""
    return _DIGITS.sub("#", line.strip().lower())


def remove_repeated_lines(pages: list[PageText]) -> list[PageText]:
    if len(pages) < 3:
        return pages
    counts: Counter[str] = Counter()
    for page in pages:
        counts.update({_line_key(line) for line in page.text.splitlines() if line.strip()})
    threshold = max(2, int(len(pages) * REPEATED_LINE_PAGE_SHARE))
    repeated = {key for key, n in counts.items() if n >= threshold and len(key) < 150}
    return [
        PageText(
            number=p.number,
            text="\n".join(line for line in p.text.splitlines() if _line_key(line) not in repeated),
        )
        for p in pages
    ]


def strip_references(pages: list[PageText]) -> list[PageText]:
    """Drop everything from the last 'References' heading onwards.

    Reference lists are dense with disease and drug terms and pollute keyword retrieval.
    The *last* heading is used so that a table of contents mentioning 'References' is kept.
    """
    location: tuple[int, int] | None = None
    for page_idx, page in enumerate(pages):
        for line_idx, line in enumerate(page.text.splitlines()):
            if REFERENCES_HEADING.match(line):
                location = (page_idx, line_idx)
    if location is None:
        return pages
    page_idx, line_idx = location
    # Only strip when the heading is in the second half of the document.
    if page_idx < len(pages) / 2:
        return pages
    kept = pages[:page_idx]
    head = "\n".join(pages[page_idx].text.splitlines()[:line_idx])
    if head.strip():
        kept.append(PageText(number=pages[page_idx].number, text=head))
    return kept


def clean_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("­", "")  # soft hyphen
    text = _HYPHEN_BREAK.sub(r"\1\2", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def normalize_pages(pages: list[PageText]) -> list[PageText]:
    pages = remove_repeated_lines(pages)
    pages = strip_references(pages)
    return [PageText(number=p.number, text=clean_text(p.text)) for p in pages]
