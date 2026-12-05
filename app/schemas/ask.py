from pydantic import BaseModel, Field

from app.core.config import RetrievalMode
from app.generation.answer_service import AnswerStatus
from app.schemas.search import ChunkOut, FiltersIn

DISCLAIMER = (
    "Research support only. Generated from the indexed literature; verify against the cited "
    "sources. Not a substitute for clinical judgment, diagnosis or individualized treatment."
)


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    mode: RetrievalMode | None = None
    top_k: int | None = Field(default=None, ge=1, le=30)
    filters: FiltersIn = Field(default_factory=FiltersIn)
    include_sources: bool = Field(
        default=False, description="Also return every passage given to the model, cited or not."
    )


class CitationOut(BaseModel):
    number: int = Field(description="The [n] marker used in the answer text.")
    chunk_id: str
    document_id: str
    title: str | None
    filename: str
    authors: list[str]
    year: int | None
    journal: str | None
    doi: str | None
    section: str
    page_start: int
    page_end: int
    text: str
    score: float


class TimingsOut(BaseModel):
    retrieval_ms: int
    generation_ms: int


class AskResponse(BaseModel):
    question: str
    status: AnswerStatus
    answer: str
    citations: list[CitationOut]
    mode: RetrievalMode
    model: str | None
    timings: TimingsOut
    sources: list[ChunkOut] | None = None
    disclaimer: str = DISCLAIMER
