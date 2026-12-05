from fastapi import APIRouter

from app.api.dependencies import ServicesDep
from app.retrieval.models import RetrievedChunk
from app.schemas.search import ChunkOut, SearchRequest, SearchResponse

router = APIRouter(tags=["search"])


def chunk_out(hit: RetrievedChunk) -> ChunkOut:
    c = hit.chunk
    return ChunkOut(
        chunk_id=c.chunk_id,
        document_id=c.document_id,
        title=c.title,
        filename=c.filename,
        authors=c.authors,
        year=c.year,
        category=c.category,
        section=c.section,
        page_start=c.page_start,
        page_end=c.page_end,
        text=c.text,
        score=hit.score,
        scores=hit.scores,
    )


@router.post("/search", response_model=SearchResponse)
async def search(request: SearchRequest, services: ServicesDep) -> SearchResponse:
    """Retrieve passages without generating an answer (useful for inspection and evaluation)."""
    settings = services.settings
    result = await services.retriever.retrieve(
        request.query,
        mode=request.mode or settings.retrieval_mode,
        top_k=request.top_k or settings.top_k,
        filters=request.filters.to_domain(),
    )
    return SearchResponse(
        query=result.query,
        mode=result.mode,
        latency_ms=result.latency_ms,
        results=[chunk_out(h) for h in result.chunks],
    )
