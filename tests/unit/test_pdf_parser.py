import pytest

from app.ingestion.pdf_parser import (
    EmptyPDFError,
    InvalidPDFError,
    ScannedPDFError,
    order_blocks,
    parse_pdf,
)
from tests.pdf_factory import make_image_only_pdf, make_pdf

LONG = "Metformin remains first-line therapy for type 2 diabetes in most guidelines. " * 5


def test_extracts_text_per_page_with_one_based_numbers() -> None:
    parsed = parse_pdf(make_pdf([LONG, "Second page. " + LONG]))
    assert parsed.page_count == 2
    assert [p.number for p in parsed.pages] == [1, 2]
    assert "Metformin" in parsed.pages[0].text
    assert parsed.pages[1].text.startswith("Second page")


def test_reads_embedded_metadata() -> None:
    parsed = parse_pdf(make_pdf([LONG], {"title": "Hypertension guideline", "author": "WHO"}))
    assert parsed.embedded_metadata["title"] == "Hypertension guideline"


def test_rejects_non_pdf_bytes() -> None:
    with pytest.raises(InvalidPDFError):
        parse_pdf(b"hello, I am a text file")


def test_rejects_corrupted_pdf() -> None:
    with pytest.raises(InvalidPDFError):
        parse_pdf(b"%PDF-1.7\n garbage that is not a pdf body")


def test_rejects_pdf_without_text() -> None:
    with pytest.raises(EmptyPDFError):
        parse_pdf(make_pdf(["", ""]))


def test_reports_scanned_pdf_as_ocr_unsupported() -> None:
    with pytest.raises(ScannedPDFError, match="OCR"):
        parse_pdf(make_image_only_pdf())


def test_two_column_blocks_are_read_column_by_column() -> None:
    width = 600.0
    blocks = [
        (50, 10, 550, 30, "TITLE"),  # full width
        (50, 50, 290, 100, "left-1"),
        (310, 50, 550, 100, "right-1"),
        (50, 110, 290, 160, "left-2"),
        (310, 110, 550, 160, "right-2"),
    ]
    assert order_blocks(blocks, width) == ["TITLE", "left-1", "left-2", "right-1", "right-2"]
