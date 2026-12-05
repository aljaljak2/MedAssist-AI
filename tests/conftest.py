from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from qdrant_client import AsyncQdrantClient

from app.api.container import Services, assemble_services
from app.core.config import Settings
from app.db.session import create_engine
from app.main import create_app
from tests.fakes import FakeDense, FakeLLM, FakeReranker, FakeSparse


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        database_url=f"sqlite+aiosqlite:///{tmp_path / 'test.db'}",
        upload_dir=tmp_path / "uploads",
        qdrant_collection="test_chunks",
        crossref_enabled=False,
        llm_api_key="",
        chunk_size_tokens=120,
        chunk_overlap_tokens=20,
        top_k=3,
        candidate_k=10,
        max_upload_mb=2,
        _env_file=None,  # type: ignore[call-arg]
    )


async def build_test_services(settings: Settings) -> Services:
    return await assemble_services(
        settings,
        engine=create_engine(settings.database_url),
        qdrant=AsyncQdrantClient(location=":memory:"),
        dense=FakeDense(),
        sparse=FakeSparse(),
        reranker=FakeReranker(),
        llm=FakeLLM(),
        http_client=None,
    )


@pytest.fixture
async def app(settings: Settings) -> AsyncIterator[FastAPI]:
    application = create_app(settings, services_factory=build_test_services)
    async with application.router.lifespan_context(application):
        yield application


@pytest.fixture
async def services(app: FastAPI) -> Services:
    return app.state.services


@pytest.fixture
async def client(app: FastAPI) -> AsyncIterator[AsyncClient]:
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        yield c
