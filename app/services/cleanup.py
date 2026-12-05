"""Public demo housekeeping: visitor uploads expire, the protected core corpus never does."""

import asyncio
from datetime import UTC, datetime, timedelta

from app.api.container import Services
from app.core.logging import get_logger
from app.db.document_repository import DocumentRepository
from app.services.document_service import DocumentService

log = get_logger(__name__)


async def purge_expired_uploads(services: Services, now: datetime | None = None) -> int:
    cutoff = (now or datetime.now(UTC)) - timedelta(hours=services.settings.demo_upload_ttl_hours)
    async with services.session_factory() as session:
        repo = DocumentRepository(session)
        documents = DocumentService(services.settings, repo, services.vector_store)
        expired = await repo.list_unprotected_before(cutoff)
        for document in expired:
            await documents.delete(document.id)
    if expired:
        log.info("expired_uploads_purged", count=len(expired))
    return len(expired)


async def purge_loop(services: Services, interval_s: float = 600) -> None:
    while True:
        try:
            await purge_expired_uploads(services)
        except Exception:  # keep the loop alive; the next run retries
            log.exception("expired_uploads_purge_failed")
        await asyncio.sleep(interval_s)
