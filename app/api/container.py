"""Composition root: builds the long-lived services once at startup.

Everything the routes need hangs off one ``Services`` object on ``app.state``; tests build the
same object with in-memory backends and fake models instead of patching globals.
"""

from dataclasses import dataclass

import httpx
from qdrant_client import AsyncQdrantClient
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from app.api.demo import DemoLimits
from app.core.config import Settings
from app.db.session import create_engine, create_session_factory, init_db
from app.generation.answer_service import AnswerService
from app.generation.llm import LLMClient, OpenAICompatibleLLM
from app.ingestion.pipeline import IngestionPipeline
from app.retrieval.embeddings import (
    DenseEmbedder,
    FastEmbedDense,
    FastEmbedSparse,
    SparseEmbedder,
)
from app.retrieval.reranker import FastEmbedReranker, Reranker
from app.retrieval.retriever import Retriever
from app.retrieval.vector_store import QdrantVectorStore


@dataclass
class Services:
    settings: Settings
    engine: AsyncEngine
    session_factory: async_sessionmaker[AsyncSession]
    qdrant: AsyncQdrantClient
    vector_store: QdrantVectorStore
    dense: DenseEmbedder
    sparse: SparseEmbedder
    reranker: Reranker | None
    retriever: Retriever
    llm: LLMClient
    answer_service: AnswerService
    pipeline: IngestionPipeline
    http_client: httpx.AsyncClient | None
    limits: DemoLimits

    async def close(self) -> None:
        await self.llm.close()
        if self.http_client is not None:
            await self.http_client.aclose()
        await self.qdrant.close()
        await self.engine.dispose()


async def assemble_services(
    settings: Settings,
    engine: AsyncEngine,
    qdrant: AsyncQdrantClient,
    dense: DenseEmbedder,
    sparse: SparseEmbedder,
    reranker: Reranker | None,
    llm: LLMClient,
    http_client: httpx.AsyncClient | None,
) -> Services:
    await init_db(engine)
    session_factory = create_session_factory(engine)
    vector_store = QdrantVectorStore(qdrant, settings.qdrant_collection)
    await vector_store.ensure_collection(dense.dim)
    settings.upload_dir.mkdir(parents=True, exist_ok=True)
    pipeline = IngestionPipeline(
        settings, session_factory, vector_store, dense, sparse, http_client=http_client
    )
    retriever = Retriever(vector_store, dense, sparse, reranker, settings.candidate_k)
    answer_service = AnswerService(retriever, llm, settings.min_rerank_score)
    return Services(
        settings=settings,
        engine=engine,
        session_factory=session_factory,
        qdrant=qdrant,
        vector_store=vector_store,
        dense=dense,
        sparse=sparse,
        reranker=reranker,
        retriever=retriever,
        llm=llm,
        answer_service=answer_service,
        pipeline=pipeline,
        http_client=http_client,
        limits=DemoLimits.from_settings(settings),
    )


async def build_services(settings: Settings) -> Services:
    """Production wiring: Postgres, Qdrant server, local fastembed models, Crossref client."""
    cache = settings.embedding_cache_dir
    http_client = (
        httpx.AsyncClient(headers={"User-Agent": "MedAssist-AI/0.1 (metadata lookup)"})
        if settings.crossref_enabled
        else None
    )
    return await assemble_services(
        settings,
        engine=create_engine(settings.database_url),
        qdrant=AsyncQdrantClient(url=settings.qdrant_url),
        dense=FastEmbedDense(settings.dense_model, cache),
        sparse=FastEmbedSparse(settings.sparse_model, cache),
        reranker=FastEmbedReranker(settings.reranker_model, cache),
        llm=OpenAICompatibleLLM(
            base_url=settings.llm_base_url,
            api_key=settings.llm_api_key.get_secret_value(),
            model=settings.llm_model,
            temperature=settings.llm_temperature,
            max_tokens=settings.llm_max_tokens,
            timeout_s=settings.llm_timeout_s,
        ),
        http_client=http_client,
    )
