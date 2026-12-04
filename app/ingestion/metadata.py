"""Bibliographic metadata extraction.

Priority: embedded PDF metadata (if plausible) -> text heuristics (DOI, year) -> Crossref lookup by
DOI. Fields that cannot be established stay ``None``; nothing is guessed.
"""

import re
import urllib.parse
from dataclasses import dataclass, field, replace

import httpx

from app.core.logging import get_logger
from app.ingestion.pdf_parser import PageText

log = get_logger(__name__)

# Control characters are excluded: some PDFs embed them right after the DOI.
DOI_PATTERN = re.compile(r"\b(10\.\d{4,9}/[^\s\"<>,;\x00-\x1f\x7f]+)", re.IGNORECASE)
_JUNK_VALUES = {"untitled", "unknown", "none", "anonymous", "microsoft word", "title"}
CROSSREF_URL = "https://api.crossref.org/works/{doi}"


@dataclass
class DocumentMetadata:
    title: str | None = None
    authors: list[str] = field(default_factory=list)
    year: int | None = None
    journal: str | None = None
    doi: str | None = None


def _plausible(value: str | None) -> str | None:
    if not value:
        return None
    value = value.strip()
    if len(value) < 4 or value.lower() in _JUNK_VALUES or value.lower().endswith((".doc", ".docx")):
        return None
    return value


def find_doi(text: str) -> str | None:
    match = DOI_PATTERN.search(text)
    if not match:
        return None
    return match.group(1).rstrip(".)]").lower()


def extract_metadata(pages: list[PageText], embedded: dict[str, str]) -> DocumentMetadata:
    """Extract metadata from the PDF itself, without network access."""
    first_pages = "\n".join(p.text for p in pages[:2])
    # Publication year is deliberately not guessed from free text or the PDF creation date
    # (both are often wrong); it comes from Crossref or stays empty.
    return DocumentMetadata(
        title=_plausible(embedded.get("title")),
        authors=[a] if (a := _plausible(embedded.get("author"))) else [],
        doi=find_doi(embedded.get("subject", "")) or find_doi(first_pages),
    )


def _crossref_to_metadata(message: dict) -> DocumentMetadata:
    authors = [
        " ".join(part for part in (a.get("given"), a.get("family")) if part)
        for a in message.get("author", [])
        if a.get("family")
    ]
    date_parts = (
        message.get("published-print") or message.get("published-online") or message.get("issued")
    )
    year = None
    if date_parts and date_parts.get("date-parts") and date_parts["date-parts"][0]:
        year = date_parts["date-parts"][0][0]
    titles = message.get("title") or []
    journals = message.get("container-title") or []
    return DocumentMetadata(
        title=titles[0] if titles else None,
        authors=authors,
        year=year,
        journal=journals[0] if journals else None,
        doi=(message.get("DOI") or "").lower() or None,
    )


async def enrich_from_crossref(
    meta: DocumentMetadata, client: httpx.AsyncClient, timeout_s: float = 10.0
) -> DocumentMetadata:
    """Fill missing fields from Crossref. Crossref wins for authors/year/journal because PDF
    embedded metadata often lists only the first author. Failures leave metadata unchanged."""
    if not meta.doi:
        return meta
    try:
        url = CROSSREF_URL.format(doi=urllib.parse.quote(meta.doi, safe="/"))
        response = await client.get(url, timeout=timeout_s)
        response.raise_for_status()
        remote = _crossref_to_metadata(response.json()["message"])
    except Exception as exc:  # enrichment is optional: never fail ingestion because of it
        log.warning("crossref_lookup_failed", doi=meta.doi, error=str(exc))
        return meta
    return replace(
        meta,
        title=remote.title or meta.title,
        authors=remote.authors or meta.authors,
        year=remote.year or meta.year,
        journal=remote.journal or meta.journal,
    )
