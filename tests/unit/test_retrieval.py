from collections.abc import AsyncIterator

import pytest
from qdrant_client import AsyncQdrantClient

from app.core.config import RetrievalMode
from app.retrieval.models import ChunkRecord, RetrievedChunk, SearchFilters
from app.retrieval.retriever import Retriever
from app.retrieval.vector_store import QdrantVectorStore, point_id
from tests.fakes import FakeDense, FakeReranker, FakeSparse

CHUNKS = [
    (
        "doc-who",
        0,
        "clinical_guideline",
        2022,
        "Thiazide diuretics ACE inhibitors ARBs and calcium channel blockers are first-line "
        "antihypertensive agents.",
    ),
    (
        "doc-who",
        1,
        "clinical_guideline",
        2022,
        "Treatment should start when systolic blood pressure is 140 mmHg or higher.",
    ),
    (
        "doc-glp",
        0,
        "systematic_review",
        2021,
        "GLP-1 receptor agonists reduced major adverse cardiovascular events MACE by 14 percent.",
    ),
    (
        "doc-tzp",
        0,
        "systematic_review",
        2022,
        "Tirzepatide lowered HbA1c more than semaglutide in SURPASS-2.",
    ),
    (
        "doc-cgm",
        0,
        "systematic_review",
        2024,
        "Continuous glucose monitoring improved HbA1c compared with self monitoring "
        "of blood glucose.",
    ),
]


def record(doc: str, idx: int, category: str, year: int, text: str) -> ChunkRecord:
    return ChunkRecord(
        document_id=doc,
        chunk_index=idx,
        text=text,
        section="Results",
        page_start=1,
        page_end=1,
        filename=f"{doc}.pdf",
        title=doc,
        year=year,
        category=category,
    )


@pytest.fixture
async def retriever() -> AsyncIterator[Retriever]:
    store = QdrantVectorStore(AsyncQdrantClient(location=":memory:"), "t")
    dense, sparse = FakeDense(), FakeSparse()
    await store.ensure_collection(dense.dim)
    records = [record(*c) for c in CHUNKS]
    await store.upsert(
        records,
        dense.embed_documents([r.embedding_text() for r in records]),
        sparse.embed_documents([r.text for r in records]),
    )
    yield Retriever(store, dense, sparse, FakeReranker(), candidate_k=5)
    await store.client.close()


@pytest.mark.parametrize("mode", list(RetrievalMode))
async def test_every_mode_finds_relevant_chunk(retriever: Retriever, mode: RetrievalMode) -> None:
    result = await retriever.retrieve("first-line antihypertensive agents", mode, top_k=2)
    assert result.mode is mode
    assert len(result.chunks) == 2
    assert result.chunks[0].chunk.chunk_id == "doc-who:0"


async def test_keyword_heavy_query_benefits_from_sparse(retriever: Retriever) -> None:
    result = await retriever.retrieve("SURPASS-2 tirzepatide", RetrievalMode.HYBRID, top_k=1)
    assert result.chunks[0].chunk.document_id == "doc-tzp"
    assert "rrf" in result.chunks[0].scores


async def test_rerank_mode_records_rerank_scores(retriever: Retriever) -> None:
    result = await retriever.retrieve("HbA1c glucose monitoring", RetrievalMode.HYBRID_RERANK, 3)
    assert result.chunks[0].chunk.document_id == "doc-cgm"
    scores = [c.score for c in result.chunks]
    assert scores == sorted(scores, reverse=True)


@pytest.mark.parametrize(
    ("filters", "allowed"),
    [
        (SearchFilters(document_ids=["doc-glp"]), {"doc-glp"}),
        (SearchFilters(categories=["clinical_guideline"]), {"doc-who"}),
        (SearchFilters(year_from=2022, year_to=2022), {"doc-who", "doc-tzp"}),
    ],
)
async def test_filters_restrict_results(
    retriever: Retriever, filters: SearchFilters, allowed: set[str]
) -> None:
    for mode in RetrievalMode:
        result = await retriever.retrieve("blood pressure HbA1c", mode, top_k=5, filters=filters)
        assert result.chunks
        assert {c.chunk.document_id for c in result.chunks} <= allowed


async def test_empty_collection_returns_no_chunks() -> None:
    store = QdrantVectorStore(AsyncQdrantClient(location=":memory:"), "empty")
    await store.ensure_collection(FakeDense.dim)
    retriever = Retriever(store, FakeDense(), FakeSparse(), FakeReranker())
    for mode in RetrievalMode:
        assert (await retriever.retrieve("anything at all", mode, top_k=3)).chunks == []


async def test_reupsert_overwrites_instead_of_duplicating(retriever: Retriever) -> None:
    store = retriever.vector_store
    before = await store.count()
    r = record(*CHUNKS[0])
    await store.upsert(
        [r], FakeDense().embed_documents([r.text]), FakeSparse().embed_documents([r.text])
    )
    assert await store.count() == before
    assert point_id("doc-who", 0) == point_id("doc-who", 0)


def test_fake_reranker_orders_by_overlap() -> None:
    a = RetrievedChunk(record("a", 0, "x", 2020, "blood pressure target"), 0.0)
    b = RetrievedChunk(record("b", 0, "x", 2020, "unrelated text"), 0.0)
    assert [c.chunk.document_id for c in FakeReranker().rerank("blood pressure", [b, a])] == [
        "a",
        "b",
    ]
