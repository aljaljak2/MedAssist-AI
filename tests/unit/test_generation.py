from dataclasses import dataclass

import pytest

from app.core.config import RetrievalMode
from app.generation.answer_service import AnswerService, AnswerStatus
from app.generation.citations import resolve_citations
from app.generation.prompts import build_messages
from app.retrieval.models import ChunkRecord, RetrievedChunk
from tests.fakes import FakeLLM


def hit(i: int, text: str = "passage text", rerank: float | None = None) -> RetrievedChunk:
    chunk = ChunkRecord(
        document_id=f"doc{i}",
        chunk_index=0,
        text=text,
        section="Results",
        page_start=i,
        page_end=i,
        filename=f"paper{i}.pdf",
        title=f"Paper {i}",
        year=2020 + i,
    )
    scores = {"rerank": rerank} if rerank is not None else {}
    return RetrievedChunk(chunk=chunk, score=rerank or 0.5, scores=scores)


SOURCES = [hit(1), hit(2), hit(3)]


def test_citations_renumbered_in_order_of_first_use() -> None:
    resolved = resolve_citations("A is true [3]. B too [1][3]. C [3, 1].", SOURCES)
    assert resolved.text == "A is true [1]. B too [2][1]. C [1][2]."
    assert [(c.number, c.source_index) for c in resolved.citations] == [(1, 3), (2, 1)]
    assert resolved.citations[0].hit.chunk.document_id == "doc3"
    assert resolved.invalid_markers == 0


def test_invalid_citations_are_removed() -> None:
    resolved = resolve_citations("Claim [7]. Other [2, 9]. Range [1-2].", SOURCES)
    assert resolved.text == "Claim. Other [1]. Range [2][1]."
    assert resolved.invalid_markers == 2
    assert [c.source_index for c in resolved.citations] == [2, 1]


def test_gpt_oss_lenticular_citations_are_normalized() -> None:
    text = "HbA1c fell \u30101\u2020L9-L12\u3011\u30103\u2020L1-L3\u3011. Similar \u30102, 9\u3011."
    resolved = resolve_citations(text, SOURCES)
    assert resolved.text == "HbA1c fell [1][2]. Similar [3]."
    assert [c.source_index for c in resolved.citations] == [1, 3, 2]
    assert resolved.invalid_markers == 1


def test_no_markers_means_no_citations() -> None:
    resolved = resolve_citations("An answer with no support.", SOURCES)
    assert resolved.citations == []


def test_prompt_numbers_sources_and_contains_question() -> None:
    messages = build_messages("What lowers HbA1c?", SOURCES[:2])
    assert messages[0].role == "system" and "INSUFFICIENT_EVIDENCE" in messages[0].content
    user = messages[1].content
    assert '<source id="1">' in user and '<source id="2">' in user
    assert "[1] Paper 1, 2021 | section: Results | p. 1" in user
    assert "What lowers HbA1c?" in user


@dataclass
class StubResult:
    query: str
    chunks: list[RetrievedChunk]
    latency_ms: int = 5


class StubRetriever:
    def __init__(self, chunks: list[RetrievedChunk]) -> None:
        self.chunks = chunks

    async def retrieve(self, query, mode, top_k, filters=None):
        return StubResult(query=query, chunks=self.chunks[:top_k])


async def ask(chunks, reply, mode=RetrievalMode.HYBRID, min_score=None):
    llm = FakeLLM(reply)
    service = AnswerService(StubRetriever(chunks), llm, min_score)  # type: ignore[arg-type]
    return await service.answer("question?", mode, top_k=5), llm


async def test_answer_with_valid_citations() -> None:
    result, llm = await ask(SOURCES, "Metformin lowers HbA1c [2].")
    assert result.status is AnswerStatus.ANSWERED
    assert result.answer == "Metformin lowers HbA1c [1]."
    assert result.citations[0].hit.chunk.document_id == "doc2"
    assert len(result.sources) == 3 and len(llm.calls) == 1


@pytest.mark.parametrize(
    ("reply", "reason"),
    [
        ("INSUFFICIENT_EVIDENCE", "model_declined"),
        ("**INSUFFICIENT_EVIDENCE**", "model_declined"),
        ("Probably metformin.", "no_valid_citations"),
        ("Metformin [8].", "no_valid_citations"),
    ],
)
async def test_unsupported_answers_are_withheld(reply: str, reason: str) -> None:
    result, _ = await ask(SOURCES, reply)
    assert result.status is AnswerStatus.INSUFFICIENT_EVIDENCE
    assert result.reason == reason
    assert result.citations == []
    assert "do not contain enough evidence" in result.answer


async def test_no_passages_skips_llm() -> None:
    result, llm = await ask([], "irrelevant [1].")
    assert result.reason == "no_relevant_passages"
    assert llm.calls == []


async def test_rerank_gate_filters_low_scoring_passages() -> None:
    chunks = [hit(1, rerank=4.0), hit(2, rerank=-6.0)]
    result, llm = await ask(chunks, "Yes [1].", RetrievalMode.HYBRID_RERANK, min_score=0.0)
    assert [s.chunk.document_id for s in result.sources] == ["doc1"]
    assert '<source id="2">' not in llm.calls[0][1].content

    result, llm = await ask(
        [hit(2, rerank=-6.0)], "Yes [1].", RetrievalMode.HYBRID_RERANK, min_score=0.0
    )
    assert result.reason == "no_relevant_passages" and llm.calls == []
