import json

import httpx
import pytest

from frontend.api_client import ApiClient, ApiError
from frontend.render import answer_to_html, authors_label, citation_card_html, page_label

CITATION = {
    "number": 1,
    "title": "WHO guideline",
    "filename": "who.pdf",
    "authors": ["A One", "B Two", "C Three", "D Four"],
    "journal": "Hypertension",
    "year": 2022,
    "doi": "10.1161/HYPERTENSIONAHA.121.18192",
    "section": "Recommendations",
    "page_start": 5,
    "page_end": 6,
}


def test_answer_html_formats_paragraphs_lists_bold_and_citations() -> None:
    html = answer_to_html(
        "Tirzepatide lowers **HbA1c** more [1].\n\n- 5 mg: -0.29% [2]\n- 15 mg: -0.92% [1][2]"
    )
    assert html.startswith("<p>Tirzepatide lowers <strong>HbA1c</strong> more ")
    assert '<a class="ma-cite" href="#cite-1"' in html
    assert html.count("<li>") == 2 and "<ul>" in html


def test_numbered_lists_become_ordered_lists() -> None:
    assert answer_to_html("1. First [1]\n2. Second").startswith("<ol><li>First")


def test_untrusted_html_is_escaped_not_rendered() -> None:
    html = answer_to_html('<script>alert(1)</script> **<img src=x onerror="x()">** [1]')
    assert "<script>" not in html and "<img" not in html
    assert "&lt;script&gt;" in html and "&lt;img src=x onerror=&quot;x()&quot;&gt;" in html


def test_citation_card_escapes_fields_and_builds_safe_doi_link() -> None:
    card = citation_card_html({**CITATION, "title": '<b onclick="x()">T</b>'})
    assert "&lt;b onclick=&quot;x()&quot;&gt;" in card and "<b " not in card
    assert 'id="cite-1"' in card
    assert 'href="https://doi.org/10.1161/HYPERTENSIONAHA.121.18192"' in card
    assert "A One, B Two, C Three et al." in card
    assert "pp. 5\u20136" in card


def test_citation_card_drops_suspicious_doi() -> None:
    card = citation_card_html({**CITATION, "doi": 'javascript:alert(1)//"'})
    assert "href" not in card


def test_labels() -> None:
    assert page_label(3, 3) == "p. 3"
    assert authors_label([]) == ""
    assert authors_label(["X"]) == "X"


def test_api_error_uses_error_envelope(monkeypatch: pytest.MonkeyPatch) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            502, json={"error": {"code": "upstream_error", "message": "LLM rate limited."}}
        )

    original = httpx.Client
    monkeypatch.setattr(
        httpx, "Client", lambda **kw: original(transport=httpx.MockTransport(handler), **kw)
    )
    with pytest.raises(ApiError) as exc:
        ApiClient(base_url="http://api.test").ask("question?")
    assert exc.value.message == "LLM rate limited." and exc.value.status_code == 502


def test_api_unreachable_gives_friendly_message(monkeypatch: pytest.MonkeyPatch) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    original = httpx.Client
    monkeypatch.setattr(
        httpx, "Client", lambda **kw: original(transport=httpx.MockTransport(handler), **kw)
    )
    with pytest.raises(ApiError, match="Cannot reach the MedAssist API"):
        ApiClient(base_url="http://api.test").health()


def test_ask_sends_only_set_options(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(json.loads(request.content))
        return httpx.Response(200, json={"status": "answered"})

    original = httpx.Client
    monkeypatch.setattr(
        httpx, "Client", lambda **kw: original(transport=httpx.MockTransport(handler), **kw)
    )
    ApiClient(base_url="http://api.test").ask("q?", mode="hybrid")
    assert seen == {"question": "q?", "filters": {}, "mode": "hybrid"}


def test_selection_resolves_position_to_document_id() -> None:
    from frontend.selection import resolve_selection

    assert resolve_selection([1], ["a", "b", "c"]) == "b"
    assert resolve_selection([], ["a"]) is None


def test_selection_out_of_range_is_ignored_not_a_crash() -> None:
    # The reported bug: last row selected, document deleted, table now one row shorter.
    from frontend.selection import resolve_selection

    assert resolve_selection([10], ["a"] * 10) is None
    assert resolve_selection([-1], ["a"]) is None


def test_selection_is_dropped_when_rows_change() -> None:
    # A re-sort (e.g. a title filled in after processing) must never retarget a delete.
    from frontend.selection import selection_is_current

    assert selection_is_current(["a", "b"], ["a", "b"])
    assert not selection_is_current(["a", "b"], ["b", "a"])
    assert not selection_is_current(["a", "b", "c"], ["a", "c"])
    assert not selection_is_current(None, ["a"])


def test_visitor_ip_is_forwarded_to_the_api(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["ip"] = request.headers.get("X-Client-IP")
        return httpx.Response(200, json={"status": "ok"})

    original = httpx.Client
    monkeypatch.setattr(
        httpx, "Client", lambda **kw: original(transport=httpx.MockTransport(handler), **kw)
    )
    ApiClient(
        base_url="http://api.test", headers_provider=lambda: {"X-Client-IP": "1.2.3.4"}
    ).health()
    assert seen["ip"] == "1.2.3.4"


def test_visitor_headers_are_empty_outside_a_streamlit_session() -> None:
    from frontend.visitor import visitor_headers

    assert visitor_headers() == {}
