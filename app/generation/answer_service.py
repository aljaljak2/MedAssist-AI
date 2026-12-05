"""Grounded question answering: retrieve -> (gate) -> generate -> resolve citations.

An answer is only returned when it is backed by at least one valid citation. Otherwise the
response says the indexed literature does not contain enough evidence, rather than letting an
uncited (possibly hallucinated) answer through.
"""

import time
from dataclasses import dataclass
from enum import StrEnum

from app.core.config import RetrievalMode
from app.core.logging import get_logger
from app.generation.citations import Citation, resolve_citations
from app.generation.llm import LLMClient
from app.generation.prompts import INSUFFICIENT_EVIDENCE, build_messages
from app.retrieval.models import RetrievedChunk, SearchFilters
from app.retrieval.retriever import Retriever

log = get_logger(__name__)

NO_EVIDENCE_MESSAGE = (
    "The indexed documents do not contain enough evidence to answer this question."
)


class AnswerStatus(StrEnum):
    ANSWERED = "answered"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"


@dataclass(frozen=True)
class GroundedAnswer:
    question: str
    status: AnswerStatus
    answer: str
    citations: list[Citation]
    sources: list[RetrievedChunk]  # everything given to the model, cited or not
    mode: RetrievalMode
    model: str | None
    retrieval_ms: int
    generation_ms: int
    reason: str | None = None  # why the answer was withheld, for logs and evaluation


class AnswerService:
    def __init__(
        self, retriever: Retriever, llm: LLMClient, min_rerank_score: float | None = None
    ) -> None:
        self.retriever = retriever
        self.llm = llm
        self.min_rerank_score = min_rerank_score

    def _relevant(self, chunks: list[RetrievedChunk], mode: RetrievalMode) -> list[RetrievedChunk]:
        # Only cross-encoder scores are calibrated enough to threshold; RRF scores are ranks.
        if mode is not RetrievalMode.HYBRID_RERANK or self.min_rerank_score is None:
            return chunks
        return [c for c in chunks if c.scores.get("rerank", c.score) >= self.min_rerank_score]

    async def answer(
        self,
        question: str,
        mode: RetrievalMode,
        top_k: int,
        filters: SearchFilters | None = None,
    ) -> GroundedAnswer:
        retrieval = await self.retriever.retrieve(question, mode, top_k, filters)
        sources = self._relevant(retrieval.chunks, mode)

        def withheld(reason: str, generation_ms: int = 0, model: str | None = None):
            log.info("answer_withheld", reason=reason, mode=mode.value, hits=len(sources))
            return GroundedAnswer(
                question=retrieval.query,
                status=AnswerStatus.INSUFFICIENT_EVIDENCE,
                answer=NO_EVIDENCE_MESSAGE,
                citations=[],
                sources=sources,
                mode=mode,
                model=model,
                retrieval_ms=retrieval.latency_ms,
                generation_ms=generation_ms,
                reason=reason,
            )

        if not sources:
            return withheld("no_relevant_passages")

        start = time.perf_counter()
        completion = await self.llm.complete(build_messages(retrieval.query, sources))
        generation_ms = round((time.perf_counter() - start) * 1000)

        if completion.text.lstrip("*_` ").upper().startswith(INSUFFICIENT_EVIDENCE):
            return withheld("model_declined", generation_ms, completion.model)

        resolved = resolve_citations(completion.text, sources)
        if resolved.invalid_markers:
            log.warning("invalid_citations_removed", count=resolved.invalid_markers)
        if not resolved.citations:
            return withheld("no_valid_citations", generation_ms, completion.model)

        log.info(
            "answer_generated",
            mode=mode.value,
            sources=len(sources),
            cited=len(resolved.citations),
            retrieval_ms=retrieval.latency_ms,
            generation_ms=generation_ms,
        )
        return GroundedAnswer(
            question=retrieval.query,
            status=AnswerStatus.ANSWERED,
            answer=resolved.text,
            citations=resolved.citations,
            sources=sources,
            mode=mode,
            model=completion.model,
            retrieval_ms=retrieval.latency_ms,
            generation_ms=generation_ms,
        )
