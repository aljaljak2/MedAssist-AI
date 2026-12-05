from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from pydantic import SecretStr

from app.api.container import Services
from app.core.config import Settings
from app.main import create_app
from app.services.cleanup import purge_expired_uploads
from tests.conftest import build_test_services
from tests.integration.test_documents_api import GUIDELINE_PAGES, upload
from tests.pdf_factory import make_pdf

ADMIN = {"X-Admin-Token": "s3cret"}


@pytest.fixture
def demo_settings(settings: Settings) -> Settings:
    return settings.model_copy(
        update={
            "public_demo": True,
            "admin_token": SecretStr("s3cret"),
            "demo_ask_per_ip_per_hour": 2,
            "demo_ask_per_day": 3,
            "demo_uploads_per_ip_per_day": 1,
            "demo_max_visitor_documents": 5,
        }
    )


@pytest.fixture
async def demo_app(demo_settings: Settings) -> AsyncIterator[FastAPI]:
    application = create_app(demo_settings, services_factory=build_test_services)
    async with application.router.lifespan_context(application):
        yield application


@pytest.fixture
async def demo(demo_app: FastAPI) -> AsyncIterator[AsyncClient]:
    async with AsyncClient(transport=ASGITransport(app=demo_app), base_url="http://t") as c:
        yield c


def pdf(tag: str) -> bytes:
    return make_pdf([f"{tag}\n\n" + GUIDELINE_PAGES[1]])


async def test_admin_uploads_are_protected_from_visitors(demo: AsyncClient) -> None:
    response = await demo.post(
        "/api/v1/documents/upload",
        files={"file": ("core.pdf", pdf("core"), "application/pdf")},
        headers=ADMIN,
    )
    doc = response.json()["document"]
    assert doc["protected"] is True

    denied = await demo.delete(f"/api/v1/documents/{doc['id']}")
    assert denied.status_code == 403
    assert denied.json()["error"]["code"] == "forbidden"
    assert (await demo.delete(f"/api/v1/documents/{doc['id']}", headers=ADMIN)).status_code == 204


async def test_visitor_uploads_are_limited_per_ip_but_deletable(demo: AsyncClient) -> None:
    first = await upload(demo, pdf("one"), name="one.pdf")
    assert first.status_code == 202 and first.json()["document"]["protected"] is False

    again = await upload(demo, pdf("two"), name="two.pdf")
    assert again.status_code == 429
    # A different visitor (as forwarded by the proxy) has its own allowance.
    other = await demo.post(
        "/api/v1/documents/upload",
        files={"file": ("two.pdf", pdf("two"), "application/pdf")},
        headers={"X-Client-IP": "203.0.113.9"},
    )
    assert other.status_code == 202

    doc_id = first.json()["document"]["id"]
    assert (await demo.delete(f"/api/v1/documents/{doc_id}")).status_code == 204


async def test_rejected_upload_does_not_use_the_allowance(demo: AsyncClient) -> None:
    bad = await demo.post(
        "/api/v1/documents/upload", files={"file": ("x.txt", b"hello", "text/plain")}
    )
    assert bad.status_code == 422
    assert (await upload(demo, pdf("ok"), name="ok.pdf")).status_code == 202


async def test_visitor_library_is_capped(demo: AsyncClient, demo_app: FastAPI) -> None:
    demo_app.state.services.settings.demo_max_visitor_documents = 1
    assert (await upload(demo, pdf("a"), name="a.pdf")).status_code == 202
    full = await demo.post(
        "/api/v1/documents/upload",
        files={"file": ("b.pdf", pdf("b"), "application/pdf")},
        headers={"X-Client-IP": "198.51.100.7"},
    )
    assert full.status_code == 429 and "full" in full.json()["error"]["message"]


async def test_questions_are_limited_per_ip_and_globally(demo: AsyncClient) -> None:
    body = {"question": "What are first-line drugs for hypertension?"}
    for _ in range(2):
        assert (await demo.post("/api/v1/ask", json=body)).status_code == 200
    limited = await demo.post("/api/v1/ask", json=body)
    assert limited.status_code == 429
    assert limited.json()["error"]["code"] == "rate_limited"

    # Another visitor still has an hourly allowance, until the shared daily budget (3) runs out.
    other = {"X-Client-IP": "203.0.113.9"}
    assert (await demo.post("/api/v1/ask", json=body, headers=other)).status_code == 200
    exhausted = await demo.post("/api/v1/ask", json=body, headers=other)
    assert exhausted.status_code == 429 and "today" in exhausted.json()["error"]["message"]

    # The admin is never limited.
    assert (await demo.post("/api/v1/ask", json=body, headers=ADMIN)).status_code == 200


async def test_expired_visitor_uploads_are_purged_but_corpus_kept(
    demo: AsyncClient, demo_app: FastAPI
) -> None:
    services: Services = demo_app.state.services
    core = await demo.post(
        "/api/v1/documents/upload",
        files={"file": ("core.pdf", pdf("core"), "application/pdf")},
        headers=ADMIN,
    )
    visitor = await upload(demo, pdf("visitor"), name="visitor.pdf")
    visitor_id = visitor.json()["document"]["id"]
    assert await services.vector_store.count(visitor_id) > 0

    assert await purge_expired_uploads(services) == 0  # nothing old enough yet
    later = datetime.now(UTC) + timedelta(hours=25)
    assert await purge_expired_uploads(services, now=later) == 1

    remaining = (await demo.get("/api/v1/documents")).json()["items"]
    assert [d["id"] for d in remaining] == [core.json()["document"]["id"]]
    assert await services.vector_store.count(visitor_id) == 0


async def test_demo_off_by_default_has_no_limits(client: AsyncClient) -> None:
    config = (await client.get("/api/v1/config")).json()
    assert config["public_demo"] is False
    for name in ("a", "b"):
        assert (await upload(client, pdf(name), name=f"{name}.pdf")).status_code == 202


async def test_public_config(demo: AsyncClient) -> None:
    config = (await demo.get("/api/v1/config")).json()
    assert config == {
        "public_demo": True,
        "max_upload_mb": 2,
        "upload_ttl_hours": 24,
        "uploads_per_day": 1,
        "questions_per_hour": 2,
    }
    assert "s3cret" not in str(config)
