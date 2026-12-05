from fastapi import APIRouter

from app.api.dependencies import ServicesDep
from app.core.config import get_settings

router = APIRouter(tags=["health"])


@router.get("/health")
async def health() -> dict[str, str]:
    settings = get_settings()
    return {"status": "ok", "app": settings.app_name, "environment": settings.environment}


@router.get("/config")
async def public_config(services: ServicesDep) -> dict[str, object]:
    """Settings the UI needs to explain demo limits. Contains nothing secret."""
    s = services.settings
    return {
        "public_demo": s.public_demo,
        "max_upload_mb": s.max_upload_mb,
        "upload_ttl_hours": s.demo_upload_ttl_hours,
        "uploads_per_day": s.demo_uploads_per_ip_per_day,
        "questions_per_hour": s.demo_ask_per_ip_per_hour,
    }
