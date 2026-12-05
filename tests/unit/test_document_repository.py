from collections.abc import AsyncIterator

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.document_repository import DocumentFilters, DocumentRepository
from app.db.models import Document
from app.db.session import create_engine, create_session_factory, init_db


@pytest.fixture
async def repo() -> AsyncIterator[DocumentRepository]:
    engine = create_engine("sqlite+aiosqlite:///:memory:")
    await init_db(engine)
    factory = create_session_factory(engine)
    session: AsyncSession
    async with factory() as session:
        yield DocumentRepository(session)
    await engine.dispose()


def doc(sha: str, **kwargs: object) -> Document:
    return Document(filename=f"{sha}.pdf", sha256=sha, size_bytes=10, **kwargs)


async def test_add_get_and_find_by_hash(repo: DocumentRepository) -> None:
    saved = await repo.add(doc("a" * 64, title="WHO guideline"))
    assert (await repo.get(saved.id)).title == "WHO guideline"
    assert (await repo.get_by_hash("a" * 64)).id == saved.id
    assert await repo.get_by_hash("b" * 64) is None


async def test_filters(repo: DocumentRepository) -> None:
    await repo.add(doc("1", category="clinical_guideline", year=2022, authors=["Paul Whelton"]))
    await repo.add(doc("2", category="systematic_review", year=2020, authors=["T Karagiannis"]))
    await repo.add(doc("3", category="systematic_review", year=2024, authors=[]))

    assert len(await repo.list(DocumentFilters(category="systematic_review"))) == 2
    assert len(await repo.list(DocumentFilters(year_from=2021))) == 2
    assert [d.sha256 for d in await repo.list(DocumentFilters(author="whelton"))] == ["1"]
    assert await repo.count_by_category() == {"clinical_guideline": 1, "systematic_review": 2}


async def test_delete(repo: DocumentRepository) -> None:
    saved = await repo.add(doc("x"))
    await repo.delete(saved)
    assert await repo.get(saved.id) is None
