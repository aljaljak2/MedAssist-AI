from httpx import AsyncClient

from app.api.container import Services
from tests.pdf_factory import make_image_only_pdf, make_pdf

GUIDELINE_PAGES = [
    "Hypertension Pharmacological Treatment: A Guideline\n\nMethods\n"
    + "The guideline group reviewed randomized trials of antihypertensive drugs. " * 8,
    "Recommendations\n"
    + "Thiazide-like diuretics, ACE inhibitors, ARBs and calcium channel blockers are "
    "recommended as first-line agents for adults with hypertension. " * 6,
]


async def upload(client: AsyncClient, data: bytes, name: str = "guideline.pdf", **form: str):
    return await client.post(
        "/api/v1/documents/upload",
        files={"file": (name, data, "application/pdf")},
        data=form,
    )


async def test_upload_processes_and_indexes_document(
    client: AsyncClient, services: Services
) -> None:
    response = await upload(client, make_pdf(GUIDELINE_PAGES), category="clinical_guideline")
    assert response.status_code == 202
    document_id = response.json()["document"]["id"]

    # Background ingestion has run by the time the ASGI call returns.
    document = (await client.get(f"/api/v1/documents/{document_id}")).json()
    assert document["status"] == "ready", document["error"]
    assert document["category"] == "clinical_guideline"
    assert document["page_count"] == 2
    assert document["chunk_count"] >= 2
    assert await services.vector_store.count(document_id) == document["chunk_count"]

    hits = await services.vector_store.search_dense(
        services.dense.embed_query("first-line agents hypertension"), limit=1
    )
    assert hits[0].chunk.document_id == document_id
    assert hits[0].chunk.section == "Recommendations"
    assert hits[0].chunk.page_start == 2


async def test_duplicate_upload_is_rejected_with_existing_id(client: AsyncClient) -> None:
    data = make_pdf(GUIDELINE_PAGES)
    first = (await upload(client, data)).json()["document"]["id"]
    second = await upload(client, data, name="renamed.pdf")
    assert second.status_code == 409
    assert second.json()["error"]["details"]["document_id"] == first


async def test_rejects_non_pdf(client: AsyncClient) -> None:
    response = await upload(client, b"plain text", name="notes.txt")
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_input"


async def test_rejects_oversized_file(client: AsyncClient) -> None:
    response = await upload(client, b"%PDF" + b"0" * (3 * 1024 * 1024))
    assert response.status_code == 413


async def test_rejects_unknown_category(client: AsyncClient) -> None:
    response = await upload(client, make_pdf(GUIDELINE_PAGES), category="blog_post")
    assert response.status_code == 422


async def test_scanned_pdf_is_marked_failed_with_reason(client: AsyncClient) -> None:
    document_id = (await upload(client, make_image_only_pdf())).json()["document"]["id"]
    document = (await client.get(f"/api/v1/documents/{document_id}")).json()
    assert document["status"] == "failed"
    assert "OCR" in document["error"]


async def test_list_filter_and_delete(client: AsyncClient, services: Services) -> None:
    doc_id = (
        await upload(client, make_pdf(GUIDELINE_PAGES), category="clinical_guideline")
    ).json()["document"]["id"]
    listing = (
        await client.get("/api/v1/documents", params={"category": "clinical_guideline"})
    ).json()
    assert [d["id"] for d in listing["items"]] == [doc_id]
    assert listing["by_category"] == {"clinical_guideline": 1}
    assert (await client.get("/api/v1/documents", params={"category": "textbook"})).json()[
        "items"
    ] == []

    assert (await client.delete(f"/api/v1/documents/{doc_id}")).status_code == 204
    assert (await client.get(f"/api/v1/documents/{doc_id}")).status_code == 404
    assert await services.vector_store.count(doc_id) == 0
    assert not list(services.settings.upload_dir.glob("*.pdf"))


async def test_unknown_document_returns_404(client: AsyncClient) -> None:
    response = await client.get("/api/v1/documents/00000000-0000-0000-0000-000000000000")
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "not_found"
