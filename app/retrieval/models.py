from dataclasses import dataclass, field


@dataclass(frozen=True)
class ChunkRecord:
    """A chunk as stored in the vector store payload: text plus everything a citation needs."""

    document_id: str
    chunk_index: int
    text: str
    section: str
    page_start: int
    page_end: int
    filename: str
    title: str | None = None
    authors: list[str] = field(default_factory=list)
    year: int | None = None
    journal: str | None = None
    doi: str | None = None
    category: str = "unknown"

    @property
    def chunk_id(self) -> str:
        return f"{self.document_id}:{self.chunk_index}"

    def embedding_text(self) -> str:
        """Text for dense embedding, prefixed with document/section context so a chunk saying
        'the primary outcome improved' is still about *this* study."""
        title = self.title or self.filename
        return f"{title} > {self.section}\n{self.text}"


@dataclass(frozen=True)
class RetrievedChunk:
    chunk: ChunkRecord
    score: float
    # Scores from individual stages, useful for debugging and evaluation.
    scores: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class SearchFilters:
    document_ids: list[str] | None = None
    categories: list[str] | None = None
    year_from: int | None = None
    year_to: int | None = None

    def is_empty(self) -> bool:
        return not (self.document_ids or self.categories or self.year_from or self.year_to)
