"""Qdrant vector store: one collection with a dense and a sparse (BM25) named vector per chunk.

Hybrid search uses Qdrant's Query API: dense and sparse candidates are prefetched separately
and fused server-side with Reciprocal Rank Fusion, so there is a single round trip and no
second keyword index to keep in sync.
"""

import uuid
from dataclasses import asdict

from qdrant_client import AsyncQdrantClient, models

from app.retrieval.embeddings import SparseVector
from app.retrieval.models import ChunkRecord, RetrievedChunk, SearchFilters

DENSE = "dense"
SPARSE = "bm25"
_POINT_NAMESPACE = uuid.UUID("7c0f6f4e-0f0e-4d3b-9a43-9d2b8f6f1a10")


def point_id(document_id: str, chunk_index: int) -> str:
    """Deterministic id: re-ingesting a document overwrites its points instead of duplicating."""
    return str(uuid.uuid5(_POINT_NAMESPACE, f"{document_id}:{chunk_index}"))


def build_filter(filters: SearchFilters | None) -> models.Filter | None:
    if filters is None or filters.is_empty():
        return None
    must: list[models.Condition] = []
    if filters.document_ids:
        must.append(
            models.FieldCondition(
                key="document_id", match=models.MatchAny(any=filters.document_ids)
            )
        )
    if filters.categories:
        must.append(
            models.FieldCondition(key="category", match=models.MatchAny(any=filters.categories))
        )
    if filters.year_from is not None or filters.year_to is not None:
        must.append(
            models.FieldCondition(
                key="year", range=models.Range(gte=filters.year_from, lte=filters.year_to)
            )
        )
    return models.Filter(must=must)


class QdrantVectorStore:
    def __init__(self, client: AsyncQdrantClient, collection: str) -> None:
        self.client = client
        self.collection = collection

    async def ensure_collection(self, dense_dim: int) -> None:
        if await self.client.collection_exists(self.collection):
            return
        await self.client.create_collection(
            self.collection,
            vectors_config={
                DENSE: models.VectorParams(size=dense_dim, distance=models.Distance.COSINE)
            },
            sparse_vectors_config={SPARSE: models.SparseVectorParams(modifier=models.Modifier.IDF)},
        )
        for field, schema in (
            ("document_id", models.PayloadSchemaType.KEYWORD),
            ("category", models.PayloadSchemaType.KEYWORD),
            ("year", models.PayloadSchemaType.INTEGER),
        ):
            await self.client.create_payload_index(self.collection, field, field_schema=schema)

    async def upsert(
        self,
        chunks: list[ChunkRecord],
        dense: list[list[float]],
        sparse: list[SparseVector],
        batch_size: int = 128,
    ) -> None:
        points = [
            models.PointStruct(
                id=point_id(c.document_id, c.chunk_index),
                vector={
                    DENSE: d,
                    SPARSE: models.SparseVector(indices=s.indices, values=s.values),
                },
                payload=asdict(c),
            )
            for c, d, s in zip(chunks, dense, sparse, strict=True)
        ]
        for start in range(0, len(points), batch_size):
            await self.client.upsert(self.collection, points=points[start : start + batch_size])

    async def delete_document(self, document_id: str) -> None:
        # Never None: a non-empty document filter always builds a condition. Checked explicitly
        # because a None filter here would delete every point in the collection.
        flt = build_filter(SearchFilters(document_ids=[document_id]))
        if flt is None:
            raise ValueError("Refusing to delete without a document filter")
        await self.client.delete(self.collection, points_selector=models.FilterSelector(filter=flt))

    async def count(self, document_id: str | None = None) -> int:
        flt = build_filter(SearchFilters(document_ids=[document_id])) if document_id else None
        return (await self.client.count(self.collection, count_filter=flt, exact=True)).count

    async def scroll_all(self, batch_size: int = 256) -> list[ChunkRecord]:
        """Every stored chunk (payload only). Used by evaluation to validate gold evidence."""
        chunks: list[ChunkRecord] = []
        offset: models.ExtendedPointId | None = None
        while True:
            points, offset = await self.client.scroll(
                self.collection, limit=batch_size, offset=offset, with_payload=True
            )
            chunks.extend(ChunkRecord(**(p.payload or {})) for p in points)
            if offset is None:
                return chunks

    async def search_dense(
        self, vector: list[float], limit: int, filters: SearchFilters | None = None
    ) -> list[RetrievedChunk]:
        response = await self.client.query_points(
            self.collection,
            query=vector,
            using=DENSE,
            query_filter=build_filter(filters),
            limit=limit,
            with_payload=True,
        )
        return [_to_retrieved(p, "dense") for p in response.points]

    async def search_sparse(
        self, vector: SparseVector, limit: int, filters: SearchFilters | None = None
    ) -> list[RetrievedChunk]:
        response = await self.client.query_points(
            self.collection,
            query=models.SparseVector(indices=vector.indices, values=vector.values),
            using=SPARSE,
            query_filter=build_filter(filters),
            limit=limit,
            with_payload=True,
        )
        return [_to_retrieved(p, "sparse") for p in response.points]

    async def search_hybrid(
        self,
        dense: list[float],
        sparse: SparseVector,
        limit: int,
        candidate_limit: int,
        filters: SearchFilters | None = None,
    ) -> list[RetrievedChunk]:
        flt = build_filter(filters)
        response = await self.client.query_points(
            self.collection,
            prefetch=[
                models.Prefetch(query=dense, using=DENSE, filter=flt, limit=candidate_limit),
                models.Prefetch(
                    query=models.SparseVector(indices=sparse.indices, values=sparse.values),
                    using=SPARSE,
                    filter=flt,
                    limit=candidate_limit,
                ),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=limit,
            with_payload=True,
        )
        return [_to_retrieved(p, "rrf") for p in response.points]


def _to_retrieved(point: models.ScoredPoint, stage: str) -> RetrievedChunk:
    payload = dict(point.payload or {})
    return RetrievedChunk(
        chunk=ChunkRecord(**payload), score=point.score, scores={stage: point.score}
    )
