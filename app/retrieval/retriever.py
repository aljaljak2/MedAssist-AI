"""Retrieval strategies, kept separate from answer generation so they can be evaluated alone.

- semantic:       dense vector search only
- hybrid:         dense + BM25 fused with Reciprocal Rank Fusion (server-side in Qdrant)
- hybrid_rerank:  hybrid candidates (``candidate_k``) reordered by a cross-encoder, cut to top_k
"""

import asyncio
import time
from dataclasses import dataclass

from app.core.config import RetrievalMode
from app.core.logging import get_logger
from app.retrieval.embeddings import DenseEmbedder, SparseEmbedder
from app.retrieval.models import RetrievedChunk, SearchFilters
from app.retrieval.reranker import Reranker
from app.retrieval.vector_store import QdrantVectorStore

log = get_logger(__name__)


@dataclass(frozen=True)
class RetrievalResult:
    query: str
    mode: RetrievalMode
    chunks: list[RetrievedChunk]
    latency_ms: int


class Retriever:
    def __init__(
        self,
        vector_store: QdrantVectorStore,
        dense: DenseEmbedder,
        sparse: SparseEmbedder,
        reranker: Reranker | None,
        candidate_k: int = 30,
    ) -> None:
        self.vector_store = vector_store
        self.dense = dense
        self.sparse = sparse
        self.reranker = reranker
        self.candidate_k = candidate_k

    async def retrieve(
        self,
        query: str,
        mode: RetrievalMode,
        top_k: int,
        filters: SearchFilters | None = None,
    ) -> RetrievalResult:
        start = time.perf_counter()
        query = query.strip()
        dense_vec = await asyncio.to_thread(self.dense.embed_query, query)

        if mode is RetrievalMode.SEMANTIC:
            chunks = await self.vector_store.search_dense(dense_vec, top_k, filters)
        else:
            sparse_vec = await asyncio.to_thread(self.sparse.embed_query, query)
            candidate_k = max(self.candidate_k, top_k)
            rerank = mode is RetrievalMode.HYBRID_RERANK and self.reranker is not None
            chunks = await self.vector_store.search_hybrid(
                dense_vec,
                sparse_vec,
                limit=candidate_k if rerank else top_k,
                candidate_limit=candidate_k,
                filters=filters,
            )
            if rerank:
                assert self.reranker is not None
                chunks = (await asyncio.to_thread(self.reranker.rerank, query, chunks))[:top_k]

        latency = round((time.perf_counter() - start) * 1000)
        log.info("retrieval", mode=mode.value, top_k=top_k, hits=len(chunks), ms=latency)
        return RetrievalResult(query=query, mode=mode, chunks=chunks, latency_ms=latency)
