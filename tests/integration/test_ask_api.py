from httpx import AsyncClient

from app.api.container import Services
from tests.integration.test_documents_api import GUIDELINE_PAGES, upload
from tests.pdf_factory import make_pdf

QUESTION = {"question": "What are first-line agents for hypertension?"}


async def test_ask_returns_answer_with_resolved_citations(
    client: AsyncClient, services: Services
) -> None:
    doc_id = (await upload(client, make_pdf(GUIDELINE_PAGES))).json()["document"]["id"]

    response = await client.post("/api/v1/ask", json={**QUESTION, "include_sources": True})
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "answered"
    assert body["answer"].endswith("[1].")
    citation = body["citations"][0]
    assert citation["number"] == 1
    assert citation["document_id"] == doc_id
    assert citation["page_start"] == 2
    assert citation["section"] == "Recommendations"
    assert body["sources"] and body["disclaimer"]
    assert body["model"] == "fake-llm"

    # The prompt sent to the model contains the retrieved passage text.
    prompt = services.llm.calls[-1][1].content  # type: ignore[attr-defined]
    assert "first-line agents" in prompt


async def test_ask_without_documents_reports_insufficient_evidence(
    client: AsyncClient, services: Services
) -> None:
    response = await client.post("/api/v1/ask", json=QUESTION)
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "insufficient_evidence"
    assert body["citations"] == []
    assert body["sources"] is None
    assert services.llm.calls == []  # type: ignore[attr-defined]


async def test_ask_llm_failure_maps_to_502(client: AsyncClient, services: Services) -> None:
    await upload(client, make_pdf(GUIDELINE_PAGES))
    services.llm.fail = True  # type: ignore[attr-defined]
    response = await client.post("/api/v1/ask", json=QUESTION)
    assert response.status_code == 502
    assert response.json()["error"]["code"] == "upstream_error"


async def test_ask_validation(client: AsyncClient) -> None:
    assert (await client.post("/api/v1/ask", json={"question": "x"})).status_code == 422
    bad_mode = await client.post("/api/v1/ask", json={**QUESTION, "mode": "magic"})
    assert bad_mode.status_code == 422
