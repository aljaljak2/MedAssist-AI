"""Rule-based document category classification from title and opening text.

Transparent keyword rules are preferred over an LLM call here: they are free, deterministic and
easy to audit. A user-supplied category always takes precedence.
"""

from enum import StrEnum


class DocumentCategory(StrEnum):
    CLINICAL_GUIDELINE = "clinical_guideline"
    SYSTEMATIC_REVIEW = "systematic_review"  # includes meta-analyses
    RESEARCH_PAPER = "research_paper"
    TEXTBOOK = "textbook"
    OFFICIAL_PUBLICATION = "official_publication"
    UNKNOWN = "unknown"


_RULES: list[tuple[DocumentCategory, tuple[str, ...]]] = [
    (
        DocumentCategory.CLINICAL_GUIDELINE,
        (
            "guideline",
            "consensus statement",
            "position statement",
            "standards of care",
            "recommendations for",
        ),
    ),
    (DocumentCategory.SYSTEMATIC_REVIEW, ("systematic review", "meta-analysis", "meta-analyses")),
    (DocumentCategory.TEXTBOOK, ("textbook", "chapter")),
    (DocumentCategory.OFFICIAL_PUBLICATION, ("world health organization report", "fact sheet")),
]


def classify_document(title: str | None, opening_text: str) -> DocumentCategory:
    title_l = (title or "").lower()
    head_l = opening_text[:3000].lower()
    # Title evidence is stronger than body text, so check it first for every rule.
    for haystack in (title_l, head_l):
        for category, keywords in _RULES:
            if any(k in haystack for k in keywords):
                return category
    return DocumentCategory.RESEARCH_PAPER if title_l or head_l else DocumentCategory.UNKNOWN
