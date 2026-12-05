"""Ingestion pipeline: validated PDF bytes -> chunks with metadata -> embeddings -> Qdrant.

Stages are pure functions from the ingestion package; this module wires them together, records
document status, and logs each stage with timings so failures are observable.
"""

import asyncio
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager

import httpx
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings
from app.core.logging import get_logger
from app.db.document_repository import DocumentRepository
from app.db.models import DocumentStatus
from app.ingestion.chunking import chunk_pages
from app.ingestion.classify import DocumentCategory, classify_document
from app.ingestion.metadata import enrich_from_crossref, extract_metadata
from app.ingestion.normalize import normalize_pages
from app.ingestion.pdf_parser import PDFProcessingError, parse_pdf
from app.retrieval.embeddings import DenseEmbedder, SparseEmbedder
from app.retrieval.models import ChunkRecord
from app.retrieval.vector_store import QdrantVectorStore

log = get_logger(__name__)


@contextmanager
def _stage(name: str, document_id: str) -> Iterator[None]:
    start = time.perf_counter()
    yield
    log.info(
        "ingestion_stage",
        stage=name,
        document_id=document_id,
        ms=round((time.perf_counter() - start) * 1000),
    )


class IngestionPipeline:
    def __init__(
        self,
        settings: Settings,
        session_factory: async_sessionmaker[AsyncSession],
        vector_store: QdrantVectorStore,
        dense: DenseEmbedder,
        sparse: SparseEmbedder,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.settings = settings
        self.session_factory = session_factory
        self.vector_store = vector_store
        self.dense = dense
        self.sparse = sparse
        self.http_client = http_client
        self._semaphore = asyncio.Semaphore(settings.ingestion_concurrency)

    async def run(self, document_id: uuid.UUID, data: bytes, category: str | None = None) -> None:
        """Process one document. Never raises: failures are stored on the document record.

        Documents are processed one at a time (``ingestion_concurrency``): embedding is CPU-bound,
        so parallel runs only multiply memory use. DB sessions are opened only for short status
        updates, never held during parsing or embedding.
        """
        doc_id = str(document_id)
        async with self._semaphore:
            filename = await self._update(document_id, status=DocumentStatus.PROCESSING)
            if filename is None:
                log.warning("ingestion_document_missing", document_id=doc_id)
                return
            try:
                fields = await self._process(doc_id, filename, data, category)
            except PDFProcessingError as exc:
                await self._fail(document_id, str(exc))
                return
            except Exception as exc:  # unexpected: log with traceback, store a safe message
                log.exception("ingestion_failed_unexpectedly", document_id=doc_id)
                await self._fail(document_id, f"Internal processing error ({type(exc).__name__}).")
                return
            await self._update(document_id, status=DocumentStatus.READY, error=None, **fields)
            log.info("ingestion_completed", document_id=doc_id, chunks=fields["chunk_count"])

    async def _process(
        self, doc_id: str, filename: str, data: bytes, category: str | None
    ) -> dict[str, object]:
        with _stage("parse", doc_id):
            parsed = await asyncio.to_thread(parse_pdf, data)
            pages = normalize_pages(parsed.pages)

        with _stage("metadata", doc_id):
            meta = extract_metadata(parsed.pages, parsed.embedded_metadata)
            if self.http_client is not None:
                meta = await enrich_from_crossref(meta, self.http_client)
            resolved_category = (
                category
                or classify_document(meta.title, pages[0].text if pages else "").value
                or DocumentCategory.UNKNOWN.value
            )

        with _stage("chunk", doc_id):
            chunks = chunk_pages(
                pages,
                chunk_size=self.settings.chunk_size_tokens,
                overlap=self.settings.chunk_overlap_tokens,
            )
        if not chunks:
            raise PDFProcessingError("No text chunks could be produced from this PDF.")

        records = [
            ChunkRecord(
                document_id=doc_id,
                chunk_index=c.index,
                text=c.text,
                section=c.section,
                page_start=c.page_start,
                page_end=c.page_end,
                filename=filename,
                title=meta.title,
                authors=meta.authors,
                year=meta.year,
                journal=meta.journal,
                doi=meta.doi,
                category=resolved_category,
            )
            for c in chunks
        ]

        with _stage("embed", doc_id):
            dense = await asyncio.to_thread(
                self.dense.embed_documents, [r.embedding_text() for r in records]
            )
            sparse = await asyncio.to_thread(self.sparse.embed_documents, [r.text for r in records])

        with _stage("index", doc_id):
            # Remove stale points first in case a previous attempt produced more chunks.
            await self.vector_store.delete_document(doc_id)
            await self.vector_store.upsert(records, dense, sparse)

        return {
            "title": meta.title,
            "authors": meta.authors,
            "year": meta.year,
            "journal": meta.journal,
            "doi": meta.doi,
            "category": resolved_category,
            "page_count": parsed.page_count,
            "chunk_count": len(records),
        }

    async def _update(self, document_id: uuid.UUID, **fields: object) -> str | None:
        """Apply field updates in a short-lived session; returns the filename (None if gone)."""
        async with self.session_factory() as session:
            repo = DocumentRepository(session)
            document = await repo.get(document_id)
            if document is None:  # deleted while processing
                return None
            for key, value in fields.items():
                setattr(document, key, value)
            await repo.save(document)
            return document.filename

    async def _fail(self, document_id: uuid.UUID, message: str) -> None:
        await self._update(document_id, status=DocumentStatus.FAILED, error=message)
        log.warning("ingestion_failed", document_id=str(document_id), error=message)
