"""Safe HTML rendering for untrusted text (LLM answers, document titles and passages).

Everything is HTML-escaped FIRST; only then are a few known patterns turned into markup
(bold, bullet lists, paragraphs, [n] citation chips). Neither the model nor a document can
inject HTML or scripts into the page.
"""

import html
import re

_BOLD = re.compile(r"\*\*(.+?)\*\*")
_CITATION = re.compile(r"\[(\d{1,2})\]")
_BULLET = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+")
_NUMBERED = re.compile(r"^\s*\d+[.)]\s+")


def _inline(text: str) -> str:
    text = html.escape(text, quote=True)
    text = _BOLD.sub(r"<strong>\1</strong>", text)
    return _CITATION.sub(
        r'<a class="ma-cite" href="#cite-\1" title="Jump to source \1">\1</a>', text
    )


def answer_to_html(answer: str) -> str:
    """Render an answer with paragraphs, bullet/numbered lists, bold and citation chips."""
    blocks: list[str] = []
    items: list[str] = []
    ordered = False

    def flush_list() -> None:
        nonlocal items
        if items:
            tag = "ol" if ordered else "ul"
            blocks.append(f"<{tag}>" + "".join(f"<li>{i}</li>" for i in items) + f"</{tag}>")
            items = []

    paragraph: list[str] = []

    def flush_paragraph() -> None:
        nonlocal paragraph
        if paragraph:
            blocks.append("<p>" + " ".join(paragraph) + "</p>")
            paragraph = []

    for raw in answer.splitlines():
        line = raw.strip()
        if not line:
            flush_paragraph()
            flush_list()
            continue
        if _BULLET.match(line):
            flush_paragraph()
            is_numbered = bool(_NUMBERED.match(line))
            if items and is_numbered != ordered:
                flush_list()
            ordered = is_numbered
            items.append(_inline(_BULLET.sub("", line, count=1)))
        else:
            flush_list()
            paragraph.append(_inline(line))
    flush_paragraph()
    flush_list()
    return "".join(blocks)


def esc(text: object) -> str:
    return html.escape("" if text is None else str(text), quote=True)


def page_label(start: int, end: int) -> str:
    return f"p. {start}" if start == end else f"pp. {start}\u2013{end}"


def authors_label(authors: list[str], limit: int = 3) -> str:
    if not authors:
        return ""
    if len(authors) <= limit:
        return ", ".join(authors)
    return ", ".join(authors[:limit]) + " et al."


def citation_card_html(citation: dict) -> str:
    """One source card. Every field is escaped; the DOI link is built, never taken verbatim."""
    title = citation.get("title") or citation.get("filename") or "Untitled document"
    meta = [
        authors_label(citation.get("authors") or []),
        citation.get("journal") or "",
        str(citation["year"]) if citation.get("year") else "",
    ]
    meta_html = " · ".join(esc(m) for m in meta if m)
    location = f"{citation.get('section') or 'Text'} · " + page_label(
        citation["page_start"], citation["page_end"]
    )
    doi = citation.get("doi")
    doi_html = ""
    if doi and re.fullmatch(r"10\.\d{4,9}/\S+", doi):
        doi_html = (
            f'<a class="ma-doi" href="https://doi.org/{esc(doi)}" target="_blank" '
            f'rel="noopener noreferrer">DOI {esc(doi)}</a>'
        )
    return (
        f'<div class="ma-source" id="cite-{int(citation["number"])}">'
        f'<div class="ma-source-head"><span class="ma-source-num">{int(citation["number"])}</span>'
        f'<div><div class="ma-source-title">{esc(title)}</div>'
        f'<div class="ma-source-meta">{meta_html}</div></div></div>'
        f'<div class="ma-source-loc">{esc(location)}{doi_html}</div>'
        "</div>"
    )
