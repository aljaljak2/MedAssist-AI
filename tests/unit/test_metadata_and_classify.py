import httpx

from app.ingestion.classify import DocumentCategory, classify_document
from app.ingestion.metadata import (
    DocumentMetadata,
    enrich_from_crossref,
    extract_metadata,
    find_doi,
)
from app.ingestion.pdf_parser import PageText


def test_find_doi_strips_trailing_punctuation() -> None:
    assert (
        find_doi("see https://doi.org/10.1186/s12933-021-01366-8.") == "10.1186/s12933-021-01366-8"
    )
    assert find_doi("no identifier here") is None
    assert find_doi("DOI: 10.1161/HYPERTENSIONAHA.121.18192\x08 next") == (
        "10.1161/hypertensionaha.121.18192"
    )


def test_junk_embedded_metadata_is_ignored_not_invented() -> None:
    meta = extract_metadata([PageText(1, "Some text")], {"title": "Untitled", "author": "Unknown"})
    assert meta.title is None
    assert meta.authors == []
    assert meta.year is None
    assert meta.doi is None


def test_doi_from_subject_then_text() -> None:
    meta = extract_metadata(
        [PageText(1, "DOI: 10.2196/17776")], {"subject": "Diabetologia, doi:10.1007/abc-1"}
    )
    assert meta.doi == "10.1007/abc-1"


CROSSREF_BODY = {
    "message": {
        "DOI": "10.1007/ABC-1",
        "title": ["Tirzepatide meta-analysis"],
        "author": [{"given": "Thomas", "family": "Karagiannis"}, {"given": "A", "family": "B"}],
        "container-title": ["Diabetologia"],
        "published-print": {"date-parts": [[2022, 7]]},
    }
}


async def test_crossref_enrichment_fills_fields() -> None:
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json=CROSSREF_BODY))
    async with httpx.AsyncClient(transport=transport) as client:
        meta = await enrich_from_crossref(DocumentMetadata(doi="10.1007/abc-1"), client)
    assert meta.title == "Tirzepatide meta-analysis"
    assert meta.authors == ["Thomas Karagiannis", "A B"]
    assert meta.year == 2022
    assert meta.journal == "Diabetologia"


async def test_crossref_transport_error_keeps_local_metadata() -> None:
    def boom(request: httpx.Request) -> httpx.Response:
        raise httpx.InvalidURL("bad url")

    original = DocumentMetadata(title="Local", doi="10.1/x")
    async with httpx.AsyncClient(transport=httpx.MockTransport(boom)) as client:
        assert await enrich_from_crossref(original, client) == original


async def test_crossref_failure_keeps_local_metadata() -> None:
    transport = httpx.MockTransport(lambda request: httpx.Response(503))
    original = DocumentMetadata(title="Local title", doi="10.1/x")
    async with httpx.AsyncClient(transport=transport) as client:
        assert await enrich_from_crossref(original, client) == original


def test_classification_rules() -> None:
    assert (
        classify_document("Hypertension Treatment: A WHO Guideline Executive Summary", "")
        == DocumentCategory.CLINICAL_GUIDELINE
    )
    assert (
        classify_document("Tirzepatide: a systematic review and meta-analysis", "")
        == DocumentCategory.SYSTEMATIC_REVIEW
    )
    assert classify_document("Sex differences in hypertension", "") == (
        DocumentCategory.RESEARCH_PAPER
    )
    assert classify_document(None, "") == DocumentCategory.UNKNOWN
