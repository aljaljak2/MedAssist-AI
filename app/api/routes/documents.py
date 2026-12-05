import uuid
from typing import Annotated

from fastapi import (
    APIRouter,
    BackgroundTasks,
    File,
    Form,
    Query,
    Request,
    Response,
    UploadFile,
    status,
)

from app.api.demo import client_ip, is_admin
from app.api.dependencies import DocumentServiceDep, ServicesDep
from app.api.errors import ForbiddenError, RateLimitedError
from app.db.document_repository import DocumentFilters
from app.schemas.documents import DocumentList, DocumentOut, UploadResponse

router = APIRouter(prefix="/documents", tags=["documents"])


@router.post("/upload", status_code=status.HTTP_202_ACCEPTED, response_model=UploadResponse)
async def upload_document(
    request: Request,
    background: BackgroundTasks,
    services: ServicesDep,
    documents: DocumentServiceDep,
    file: Annotated[UploadFile, File(description="Medical PDF (guideline, paper, review)")],
    category: Annotated[str | None, Form()] = None,
) -> UploadResponse:
    """Upload a PDF. Processing (extraction, chunking, embedding) runs in the background;
    poll ``GET /documents/{id}`` until ``status`` is ``ready`` or ``failed``.

    In the public demo, visitor uploads are rate-limited and expire after a set time; uploads
    with the admin token are protected (part of the core corpus)."""
    settings = services.settings
    admin = is_admin(request, settings)
    ip = client_ip(request)
    if settings.public_demo and not admin:
        if not services.limits.upload_per_ip.allowed(ip):
            raise RateLimitedError(
                f"Demo limit reached: {settings.demo_uploads_per_ip_per_day} uploads per day."
            )
        if await documents.repo.count_unprotected() >= settings.demo_max_visitor_documents:
            raise RateLimitedError(
                "The demo library is full. Visitor uploads expire after "
                f"{settings.demo_upload_ttl_hours:g} hours; please try again later."
            )
    max_bytes = settings.max_upload_mb * 1024 * 1024
    data = await file.read(max_bytes + 1)
    document = await documents.create(
        file.filename, file.content_type, data, category, protected=admin
    )
    if settings.public_demo and not admin:
        services.limits.upload_per_ip.record(ip)
    background.add_task(services.pipeline.run, document.id, data, category)
    return UploadResponse(
        document=DocumentOut.model_validate(document), message="Document accepted for processing."
    )


@router.get("", response_model=DocumentList)
async def list_documents(
    documents: DocumentServiceDep,
    category: str | None = None,
    year_from: int | None = None,
    year_to: int | None = None,
    author: str | None = None,
    status_filter: Annotated[str | None, Query(alias="status")] = None,
    limit: Annotated[int, Query(ge=1, le=500)] = 100,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> DocumentList:
    filters = DocumentFilters(
        category=category, year_from=year_from, year_to=year_to, author=author, status=status_filter
    )
    items = await documents.list(filters, limit=limit, offset=offset)
    return DocumentList(
        items=[DocumentOut.model_validate(d) for d in items],
        total=len(items),
        by_category=await documents.repo.count_by_category(),
    )


@router.get("/{document_id}", response_model=DocumentOut)
async def get_document(document_id: uuid.UUID, documents: DocumentServiceDep) -> DocumentOut:
    return DocumentOut.model_validate(await documents.get(document_id))


@router.delete("/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_document(
    document_id: uuid.UUID, request: Request, services: ServicesDep, documents: DocumentServiceDep
) -> Response:
    document = await documents.get(document_id)
    if (
        services.settings.public_demo
        and document.protected
        and not is_admin(request, services.settings)
    ):
        raise ForbiddenError("This document is part of the demo's core corpus and is protected.")
    await documents.delete(document_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
