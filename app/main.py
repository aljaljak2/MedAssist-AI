import asyncio
import contextlib
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.container import Services, build_services
from app.api.errors import register_error_handlers
from app.api.routes import ask, documents, health, search
from app.core.config import Settings, get_settings
from app.core.logging import configure_logging
from app.services.cleanup import purge_loop

API_PREFIX = "/api/v1"

ServicesFactory = Callable[[Settings], Awaitable[Services]]


def create_app(
    settings: Settings | None = None, services_factory: ServicesFactory = build_services
) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level, settings.log_json)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        services = app.state.services = await services_factory(settings)
        purge = asyncio.create_task(purge_loop(services)) if settings.public_demo else None
        yield
        if purge is not None:
            purge.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await purge
        await services.close()

    app = FastAPI(
        title=settings.app_name,
        version="0.1.0",
        description=(
            "Evidence-grounded medical question answering for healthcare professionals. "
            "Research support only: not a diagnostic or prescribing tool."
        ),
        lifespan=lifespan,
    )
    register_error_handlers(app)
    app.include_router(health.router, prefix=API_PREFIX)
    app.include_router(documents.router, prefix=API_PREFIX)
    app.include_router(search.router, prefix=API_PREFIX)
    app.include_router(ask.router, prefix=API_PREFIX)
    return app


app = create_app()
