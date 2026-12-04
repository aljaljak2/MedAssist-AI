from collections.abc import AsyncIterator
from typing import Annotated

from fastapi import Depends, Request
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.container import Services
from app.db.document_repository import DocumentRepository
from app.services.document_service import DocumentService


def get_services(request: Request) -> Services:
    return request.app.state.services


ServicesDep = Annotated[Services, Depends(get_services)]


async def get_session(services: ServicesDep) -> AsyncIterator[AsyncSession]:
    async with services.session_factory() as session:
        yield session


SessionDep = Annotated[AsyncSession, Depends(get_session)]


def get_document_service(services: ServicesDep, session: SessionDep) -> DocumentService:
    return DocumentService(services.settings, DocumentRepository(session), services.vector_store)


DocumentServiceDep = Annotated[DocumentService, Depends(get_document_service)]
