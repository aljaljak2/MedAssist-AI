"""PDF validation and page-by-page text extraction with PyMuPDF."""

from dataclasses import dataclass, field

import pymupdf

# Below this many characters per page on average we assume the PDF is scanned (image-only).
MIN_CHARS_PER_PAGE = 100


class PDFProcessingError(Exception):
    """Base class for user-facing PDF problems."""


class InvalidPDFError(PDFProcessingError):
    pass


class EncryptedPDFError(PDFProcessingError):
    pass


class EmptyPDFError(PDFProcessingError):
    pass


class ScannedPDFError(PDFProcessingError):
    pass


@dataclass(frozen=True)
class PageText:
    number: int  # 1-based, as printed to users
    text: str


@dataclass
class ParsedPDF:
    pages: list[PageText]
    embedded_metadata: dict[str, str] = field(default_factory=dict)

    @property
    def page_count(self) -> int:
        return len(self.pages)


def parse_pdf(data: bytes) -> ParsedPDF:
    """Validate a PDF and extract text per page.

    Raises a PDFProcessingError subclass with a user-readable message on failure.
    """
    if not data.startswith(b"%PDF"):
        raise InvalidPDFError("File is not a PDF (missing %PDF header).")
    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except Exception as exc:
        raise InvalidPDFError("PDF is corrupted or cannot be opened.") from exc

    with doc:
        if doc.needs_pass:
            raise EncryptedPDFError("PDF is password-protected.")
        if doc.page_count == 0:
            raise EmptyPDFError("PDF has no pages.")

        pages = [
            PageText(number=i + 1, text=_page_text(doc.load_page(i))) for i in range(doc.page_count)
        ]
        metadata = {k: v.strip() for k, v in (doc.metadata or {}).items() if v and v.strip()}

    total_chars = sum(len(p.text.strip()) for p in pages)
    if total_chars == 0:
        if any(_page_has_images(data, p.number) for p in pages[:3]):
            raise ScannedPDFError(
                "PDF appears to be scanned (no text layer). OCR is not supported yet."
            )
        raise EmptyPDFError("PDF contains no extractable text.")
    if total_chars / len(pages) < MIN_CHARS_PER_PAGE:
        raise ScannedPDFError(
            "PDF has almost no text layer and appears to be scanned. OCR is not supported yet."
        )
    return ParsedPDF(pages=pages, embedded_metadata=metadata)


FULL_WIDTH_SHARE = 0.6


def order_blocks(
    blocks: list[tuple[float, float, float, float, str]], page_width: float
) -> list[str]:
    """Order text blocks in reading order for one- and two-column layouts.

    Each block is (x0, y0, x1, y1, text). Blocks wider than ``FULL_WIDTH_SHARE`` of the page
    (titles, wide tables) act as separators: the narrower blocks above them are emitted
    left column first, then right column, each top to bottom.
    """
    mid = page_width / 2
    ordered: list[str] = []
    band: list[tuple[float, float, float, float, str]] = []

    def flush() -> None:
        left = [b for b in band if b[0] < mid - 10]
        right = [b for b in band if b[0] >= mid - 10]
        for column in (left, right):
            ordered.extend(b[4] for b in sorted(column, key=lambda b: (b[1], b[0])))
        band.clear()

    for block in sorted(blocks, key=lambda b: (b[1], b[0])):
        if (block[2] - block[0]) >= FULL_WIDTH_SHARE * page_width:
            flush()
            ordered.append(block[4])
        else:
            band.append(block)
    flush()
    return ordered


def _page_text(page: pymupdf.Page) -> str:
    # get_text("blocks") -> (x0, y0, x1, y1, text, block_no, block_type); type 0 = text
    blocks = [b[:5] for b in page.get_text("blocks") if b[6] == 0 and b[4].strip()]
    return "\n\n".join(order_blocks(blocks, page.rect.width))


def _page_has_images(data: bytes, page_number: int) -> bool:
    with pymupdf.open(stream=data, filetype="pdf") as doc:
        return bool(doc[page_number - 1].get_images())
