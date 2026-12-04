from fastapi import FastAPI

from app.api.routes import health
from app.core.config import get_settings
from app.core.logging import configure_logging

API_PREFIX = "/api/v1"


def create_app() -> FastAPI:
    settings = get_settings()
    configure_logging(settings.log_level, settings.log_json)

    app = FastAPI(
        title=settings.app_name,
        version="0.1.0",
        description=(
            "Evidence-grounded medical knowledge retrieval for healthcare professionals. "
            "Research support only: not a diagnostic or prescribing tool."
        ),
    )
    app.include_router(health.router, prefix=API_PREFIX)
    return app


app = create_app()
