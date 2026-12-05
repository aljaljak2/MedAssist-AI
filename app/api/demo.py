"""Public demo protections: per-visitor and global rate limits, admin recognition.

Visitors are identified by IP. The reverse proxy (Caddy) overwrites ``X-Client-IP`` for API
requests and the Streamlit UI forwards its visitor's address in the same header; the API itself
is never exposed directly, so the header cannot be spoofed from outside.
"""

import hmac
from dataclasses import dataclass, field

from fastapi import Request

from app.api.errors import RateLimitedError
from app.api.rate_limit import SlidingWindowLimiter
from app.core.config import Settings

HOUR = 3600.0
DAY = 24 * HOUR


@dataclass
class DemoLimits:
    ask_per_ip: SlidingWindowLimiter
    ask_global: SlidingWindowLimiter
    upload_per_ip: SlidingWindowLimiter
    enabled: bool = field(default=False)

    @classmethod
    def from_settings(cls, settings: Settings) -> "DemoLimits":
        return cls(
            ask_per_ip=SlidingWindowLimiter(settings.demo_ask_per_ip_per_hour, HOUR),
            ask_global=SlidingWindowLimiter(settings.demo_ask_per_day, DAY),
            upload_per_ip=SlidingWindowLimiter(settings.demo_uploads_per_ip_per_day, DAY),
            enabled=settings.public_demo,
        )

    def check_query(self, ip: str, kind: str, uses_llm: bool) -> None:
        """Rate-limit a search or question; raises before any work is done."""
        if not self.enabled:
            return
        key = f"{kind}:{ip}"
        if not self.ask_per_ip.allowed(key):
            minutes = -(-self.ask_per_ip.retry_after_s(key) // 60)
            raise RateLimitedError(
                f"Demo limit reached: {self.ask_per_ip.limit} questions per hour. "
                f"Please try again in about {minutes} min."
            )
        if uses_llm and not self.ask_global.allowed("global"):
            raise RateLimitedError(
                "The public demo has used its question budget for today. Please try again "
                "tomorrow, or run MedAssist locally from the GitHub repository."
            )
        self.ask_per_ip.record(key)
        if uses_llm:
            self.ask_global.record("global")


def client_ip(request: Request) -> str:
    forwarded = request.headers.get("x-client-ip", "").strip()
    if forwarded:
        return forwarded[:64]
    return request.client.host if request.client else "unknown"


def is_admin(request: Request, settings: Settings) -> bool:
    token = settings.admin_token.get_secret_value()
    supplied = request.headers.get("x-admin-token", "")
    return bool(token) and hmac.compare_digest(supplied.encode(), token.encode())
