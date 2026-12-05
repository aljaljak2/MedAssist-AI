from pydantic import BaseModel, Field, model_validator

from app.core.config import RetrievalMode
from app.retrieval.models import SearchFilters


class FiltersIn(BaseModel):
    document_ids: list[str] | None = None
    categories: list[str] | None = None
    year_from: int | None = Field(default=None, ge=1900, le=2100)
    year_to: int | None = Field(default=None, ge=1900, le=2100)

    @model_validator(mode="after")
    def check_years(self) -> "FiltersIn":
        if self.year_from and self.year_to and self.year_from > self.year_to:
            raise ValueError("year_from must not be after year_to")
        return self

    def to_domain(self) -> SearchFilters:
        return SearchFilters(**self.model_dump())


class SearchRequest(BaseModel):
    query: str = Field(min_length=3, max_length=1000)
    mode: RetrievalMode | None = None
    top_k: int | None = Field(default=None, ge=1, le=30)
    filters: FiltersIn = Field(default_factory=FiltersIn)


class ChunkOut(BaseModel):
    chunk_id: str
    document_id: str
    title: str | None
    filename: str
    authors: list[str]
    year: int | None
    category: str
    section: str
    page_start: int
    page_end: int
    text: str
    score: float
    scores: dict[str, float]


class SearchResponse(BaseModel):
    query: str
    mode: RetrievalMode
    latency_ms: int
    results: list[ChunkOut]
