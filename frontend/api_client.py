"""Thin HTTP client for the MedAssist API. The UI never imports backend code: it is a separate
client of the public API, exactly as it runs in Docker."""

import os
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import httpx

DEFAULT_API_URL = "http://localhost:8000/api/v1"


class ApiError(Exception):
    """A failed API call, with a message that is safe and useful to show in the UI."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


@dataclass
class ApiClient:
    base_url: str = os.environ.get("API_URL", DEFAULT_API_URL)
    timeout_s: float = 120.0
    # Extra headers per request, e.g. the visitor's IP for the public demo's rate limits.
    headers_provider: Callable[[], dict[str, str]] | None = None

    def _request(self, method: str, path: str, **kwargs: Any) -> Any:
        headers = self.headers_provider() if self.headers_provider else {}
        try:
            with httpx.Client(
                base_url=self.base_url, timeout=self.timeout_s, headers=headers
            ) as client:
                response = client.request(method, path, **kwargs)
        except httpx.TimeoutException as exc:
            raise ApiError("The API took too long to respond. Please try again.") from exc
        except httpx.HTTPError as exc:
            raise ApiError(
                f"Cannot reach the MedAssist API at {self.base_url}. Is it running?"
            ) from exc
        if response.status_code >= 400:
            raise ApiError(_error_message(response), response.status_code)
        return response.json() if response.content else None

    def health(self) -> dict:
        return self._request("GET", "/health")

    def config(self) -> dict:
        return self._request("GET", "/config")

    def ask(
        self,
        question: str,
        mode: str | None = None,
        top_k: int | None = None,
        filters: dict | None = None,
    ) -> dict:
        body: dict[str, Any] = {"question": question, "filters": filters or {}}
        if mode:
            body["mode"] = mode
        if top_k:
            body["top_k"] = top_k
        return self._request("POST", "/ask", json=body)

    def list_documents(self) -> dict:
        return self._request("GET", "/documents", params={"limit": 500})

    def upload_document(self, filename: str, data: bytes, category: str | None = None) -> dict:
        form = {"category": category} if category else {}
        files = {"file": (filename, data, "application/pdf")}
        return self._request("POST", "/documents/upload", files=files, data=form)

    def delete_document(self, document_id: str) -> None:
        self._request("DELETE", f"/documents/{document_id}")


def _error_message(response: httpx.Response) -> str:
    """Use the API's {"error": {"message": ...}} envelope when present."""
    try:
        error = response.json().get("error", {})
        message = error.get("message")
        details = error.get("details", {}).get("errors")
        if details:
            message = f"{message} " + "; ".join(e.get("msg", "") for e in details)
        if message:
            return str(message)
    except (ValueError, AttributeError):
        pass
    return f"The API returned an error ({response.status_code})."
