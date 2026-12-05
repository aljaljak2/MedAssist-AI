import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Document


@dataclass(frozen=True)
class DocumentFilters:
    category: str | None = None
    year_from: int | None = None
    year_to: int | None = None
    author: str | None = None
    status: str | None = None


class DocumentRepository:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def add(self, document: Document) -> Document:
        self.session.add(document)
        await self.session.commit()
        await self.session.refresh(document)
        return document

    async def get(self, document_id: uuid.UUID) -> Document | None:
        return await self.session.get(Document, document_id)

    async def get_by_hash(self, sha256: str) -> Document | None:
        result = await self.session.execute(select(Document).where(Document.sha256 == sha256))
        return result.scalar_one_or_none()

    async def list(
        self, filters: DocumentFilters | None = None, limit: int = 100, offset: int = 0
    ) -> Sequence[Document]:
        query = select(Document).order_by(Document.created_at.desc())
        f = filters or DocumentFilters()
        if f.category:
            query = query.where(Document.category == f.category)
        if f.year_from is not None:
            query = query.where(Document.year >= f.year_from)
        if f.year_to is not None:
            query = query.where(Document.year <= f.year_to)
        if f.status:
            query = query.where(Document.status == f.status)
        result = await self.session.execute(query.limit(limit).offset(offset))
        documents = result.scalars().all()
        if f.author:
            # Authors are a JSON list; filtering in Python keeps this portable across
            # Postgres and SQLite (tests). Fine for a personal library of hundreds of documents.
            needle = f.author.lower()
            documents = [d for d in documents if any(needle in a.lower() for a in d.authors)]
        return documents

    async def count_by_category(self) -> dict[str, int]:
        result = await self.session.execute(
            select(Document.category, func.count()).group_by(Document.category)
        )
        return {category: count for category, count in result.all()}

    async def count_unprotected(self) -> int:
        result = await self.session.execute(
            select(func.count()).select_from(Document).where(Document.protected.is_(False))
        )
        return int(result.scalar_one())

    async def list_unprotected_before(self, cutoff: datetime) -> Sequence[Document]:
        result = await self.session.execute(
            select(Document).where(Document.protected.is_(False), Document.created_at < cutoff)
        )
        return result.scalars().all()

    async def save(self, document: Document) -> Document:
        await self.session.commit()
        await self.session.refresh(document)
        return document

    async def delete(self, document: Document) -> None:
        await self.session.delete(document)
        await self.session.commit()
