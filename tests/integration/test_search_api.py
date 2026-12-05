from httpx import AsyncClient

from tests.integration.test_documents_api import GUIDELINE_PAGES, upload
from tests.pdf_factory import make_pdf


async def test_search_returns_scored_chunks_with_citation_metadata(client: AsyncClient) -> None:
    doc_id = (await upload(client, make_pdf(GUIDELINE_PAGES))).json()["document"]["id"]
    for mode in ("semantic", "hybrid", "hybrid_rerank"):
        response = await client.post(
            "/api/v1/search", json={"query": "first-line agents for hypertension", "mode": mode}
        )
        assert response.status_code == 200
        body = response.json()
        assert body["mode"] == mode
        top = body["results"][0]
        assert top["document_id"] == doc_id
        assert top["page_start"] == 2
        assert top["section"] == "Recommendations"


async def test_search_with_document_filter_and_validation(client: AsyncClient) -> None:
    await upload(client, make_pdf(GUIDELINE_PAGES))
    response = await client.post(
        "/api/v1/search",
        json={"query": "hypertension", "filters": {"document_ids": ["not-a-real-doc"]}},
    )
    assert response.json()["results"] == []

    bad = await client.post(
        "/api/v1/search",
        json={"query": "hypertension", "filters": {"year_from": 2024, "year_to": 2020}},
    )
    assert bad.status_code == 422
    assert (await client.post("/api/v1/search", json={"query": "x"})).status_code == 422
