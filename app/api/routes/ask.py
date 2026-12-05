from fastapi import APIRouter, Request

from app.api.demo import client_ip, is_admin
from app.api.dependencies import ServicesDep
from app.api.errors import UpstreamError
from app.api.routes.search import chunk_out
from app.generation.citations import Citation
from app.generation.llm import LLMError
from app.schemas.ask import AskRequest, AskResponse, CitationOut, TimingsOut

router = APIRouter(tags=["ask"])


def citation_out(citation: Citation) -> CitationOut:
    c = citation.hit.chunk
    return CitationOut(
        number=citation.number,
        chunk_id=c.chunk_id,
        document_id=c.document_id,
        title=c.title,
        filename=c.filename,
        authors=c.authors,
        year=c.year,
        journal=c.journal,
        doi=c.doi,
        section=c.section,
        page_start=c.page_start,
        page_end=c.page_end,
        text=c.text,
        score=citation.hit.score,
    )


@router.post("/ask", response_model=AskResponse)
async def ask(request: AskRequest, http: Request, services: ServicesDep) -> AskResponse:
    """Answer a question from the indexed literature, with citations resolved to page level.

    If the retrieved passages do not support an answer, ``status`` is
    ``insufficient_evidence`` and no answer is generated from model knowledge.
    """
    settings = services.settings
    if not is_admin(http, settings):
        services.limits.check_query(client_ip(http), "ask", uses_llm=True)
    try:
        result = await services.answer_service.answer(
            request.question,
            mode=request.mode or settings.retrieval_mode,
            top_k=request.top_k or settings.top_k,
            filters=request.filters.to_domain(),
        )
    except LLMError as exc:
        raise UpstreamError(str(exc)) from exc

    return AskResponse(
        question=result.question,
        status=result.status,
        answer=result.answer,
        citations=[citation_out(c) for c in result.citations],
        mode=result.mode,
        model=result.model,
        timings=TimingsOut(retrieval_ms=result.retrieval_ms, generation_ms=result.generation_ms),
        sources=[chunk_out(s) for s in result.sources] if request.include_sources else None,
    )
