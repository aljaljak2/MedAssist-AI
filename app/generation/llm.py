"""LLM access behind a tiny interface, so the provider is a config choice and tests need no network.

Any OpenAI-compatible endpoint works (Groq, Ollama, OpenAI, vLLM, ...), selected by
``LLM_BASE_URL`` / ``LLM_MODEL``.
"""

import time
from dataclasses import dataclass
from typing import Protocol

import openai
from openai import AsyncOpenAI

from app.core.logging import get_logger

log = get_logger(__name__)


@dataclass(frozen=True)
class ChatMessage:
    role: str  # "system" | "user" | "assistant"
    content: str


@dataclass(frozen=True)
class LLMCompletion:
    text: str
    model: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    latency_ms: int = 0


class LLMError(Exception):
    """The LLM provider failed or returned nothing usable. Message is safe to show clients."""


class LLMClient(Protocol):
    model: str

    async def complete(self, messages: list[ChatMessage]) -> LLMCompletion: ...

    async def close(self) -> None: ...


class OpenAICompatibleLLM:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        temperature: float = 0.0,
        max_tokens: int = 1200,
        timeout_s: float = 60.0,
        max_retries: int = 2,
    ) -> None:
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        # The SDK retries connection errors, 429s and 5xx with exponential backoff.
        self._client = AsyncOpenAI(
            base_url=base_url,
            api_key=api_key or "not-set",
            timeout=timeout_s,
            max_retries=max_retries,
        )

    async def complete(self, messages: list[ChatMessage]) -> LLMCompletion:
        start = time.perf_counter()
        try:
            response = await self._client.chat.completions.create(
                model=self.model,
                messages=[{"role": m.role, "content": m.content} for m in messages],  # type: ignore[misc]
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
        except openai.AuthenticationError as exc:
            log.error("llm_auth_failed", model=self.model)
            raise LLMError("The language model provider rejected the API key.") from exc
        except openai.RateLimitError as exc:
            log.warning("llm_rate_limited", model=self.model)
            raise LLMError("The language model provider is rate limiting requests.") from exc
        except openai.APIError as exc:
            log.error("llm_request_failed", model=self.model, error_type=type(exc).__name__)
            raise LLMError("The language model request failed.") from exc

        latency = round((time.perf_counter() - start) * 1000)
        text = (response.choices[0].message.content or "").strip() if response.choices else ""
        if not text:
            raise LLMError("The language model returned an empty response.")
        usage = response.usage
        log.info(
            "llm_completion",
            model=self.model,
            ms=latency,
            prompt_tokens=usage.prompt_tokens if usage else None,
            completion_tokens=usage.completion_tokens if usage else None,
        )
        return LLMCompletion(
            text=text,
            model=response.model or self.model,
            prompt_tokens=usage.prompt_tokens if usage else None,
            completion_tokens=usage.completion_tokens if usage else None,
            latency_ms=latency,
        )

    async def close(self) -> None:
        await self._client.close()
