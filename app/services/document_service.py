"""Document management: upload validation, de-duplication, storage and deletion.

Deletion removes the database row, the stored file and all vectors, so no derived data
outlives the document (see "Data retention" in the README).
"""

import hashlib
import uuid
from collections.abc import Sequence
from pathlib import Path

from app.api.errors import ConflictError, InvalidInputError, NotFoundError, PayloadTooLargeError
from app.core.config import Settings
from app.core.logging import get_logger
from app.db.document_repository import DocumentFilters, DocumentRepository
from app.db.models import Document, DocumentStatus
from app.ingestion.classify import DocumentCategory
from app.retrieval.vector_store import QdrantVectorStore

log = get_logger(__name__)
ALLOWED_CATEGORIES = {c.value for c in DocumentCategory}


class DocumentService:
    def __init__(
        self, settings: Settings, repo: DocumentRepository, vector_store: QdrantVectorStore
    ) -> None:
        self.settings = settings
        self.repo = repo
        self.vector_store = vector_store

    def validate_upload(self, filename: str | None, content_type: str | None, data: bytes) -> str:
        name = Path(filename or "").name  # strip any client-supplied directories
        if not name.lower().endswith(".pdf"):
            raise InvalidInputError("Only PDF files are accepted.")
        if content_type not in (None, "", "application/pdf", "application/octet-stream"):
            raise InvalidInputError(f"Unsupported content type: {content_type}.")
        max_bytes = self.settings.max_upload_mb * 1024 * 1024
        if len(data) > max_bytes:
            raise PayloadTooLargeError(f"File exceeds {self.settings.max_upload_mb} MB limit.")
        if not data.startswith(b"%PDF"):
            raise InvalidInputError("File content is not a valid PDF.")
        return name

    async def create(
        self,
        filename: str | None,
        content_type: str | None,
        data: bytes,
        category: str | None,
        protected: bool = False,
    ) -> Document:
        name = self.validate_upload(filename, content_type, data)
        if category is not None and category not in ALLOWED_CATEGORIES:
            raise InvalidInputError(
                f"Unknown category '{category}'.", allowed=sorted(ALLOWED_CATEGORIES)
            )
        sha256 = hashlib.sha256(data).hexdigest()
        if existing := await self.repo.get_by_hash(sha256):
            raise ConflictError(
                "This document has already been uploaded.", document_id=str(existing.id)
            )

        document_id = uuid.uuid4()
        path = self._path(document_id)
        path.write_bytes(data)
        document = await self.repo.add(
            Document(
                id=document_id,
                filename=name,
                sha256=sha256,
                size_bytes=len(data),
                status=DocumentStatus.PENDING,
                category=category or DocumentCategory.UNKNOWN.value,
                protected=protected,
            )
        )
        log.info("document_uploaded", document_id=str(document_id), size=len(data))
        return document

    async def get(self, document_id: uuid.UUID) -> Document:
        document = await self.repo.get(document_id)
        if document is None:
            raise NotFoundError("Document not found.", document_id=str(document_id))
        return document

    async def list(self, filters: DocumentFilters, limit: int, offset: int) -> Sequence[Document]:
        return await self.repo.list(filters, limit=limit, offset=offset)

    async def delete(self, document_id: uuid.UUID) -> None:
        document = await self.get(document_id)
        await self.vector_store.delete_document(str(document_id))
        self._path(document_id).unlink(missing_ok=True)
        await self.repo.delete(document)
        log.info("document_deleted", document_id=str(document_id))

    def _path(self, document_id: uuid.UUID) -> Path:
        return self.settings.upload_dir / f"{document_id}.pdf"
