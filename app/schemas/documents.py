import uuid
from datetime import datetime

from pydantic import BaseModel, ConfigDict


class DocumentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    filename: str
    status: str
    error: str | None
    title: str | None
    authors: list[str]
    year: int | None
    journal: str | None
    doi: str | None
    category: str
    page_count: int | None
    chunk_count: int | None
    protected: bool
    size_bytes: int
    created_at: datetime


class DocumentList(BaseModel):
    items: list[DocumentOut]
    total: int
    by_category: dict[str, int]


class UploadResponse(BaseModel):
    document: DocumentOut
    message: str
