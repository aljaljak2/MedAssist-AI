"""Deterministic fake models so tests run offline, fast, and without API keys.

The fake embedders hash words into vectors, so texts sharing words are genuinely more similar.
That keeps retrieval tests meaningful instead of returning arbitrary order.
"""

import hashlib
import math
import re
from dataclasses import replace

from app.generation.llm import ChatMessage, LLMCompletion, LLMError
from app.retrieval.embeddings import SparseVector
from app.retrieval.models import RetrievedChunk

_WORD = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def _bucket(word: str, size: int) -> int:
    return int(hashlib.md5(word.encode()).hexdigest(), 16) % size


class FakeDense:
    dim = 64

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for word in _tokens(text):
            vec[_bucket(word, self.dim)] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


class FakeSparse:
    def _embed(self, text: str) -> SparseVector:
        counts: dict[int, float] = {}
        for word in _tokens(text):
            idx = _bucket(word, 100_000)
            counts[idx] = counts.get(idx, 0.0) + 1.0
        return SparseVector(indices=list(counts), values=list(counts.values()))

    def embed_documents(self, texts: list[str]) -> list[SparseVector]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> SparseVector:
        return self._embed(text)


class FakeReranker:
    """Scores by the share of query words present in the passage (a crude cross-encoder)."""

    def rerank(self, query: str, candidates: list[RetrievedChunk]) -> list[RetrievedChunk]:
        q = set(_tokens(query))
        rescored = [
            replace(c, score=len(q & set(_tokens(c.chunk.text))) / (len(q) or 1))
            for c in candidates
        ]
        return sorted(rescored, key=lambda c: c.score, reverse=True)


class FakeLLM:
    """Returns a scripted reply (default: cites passage [1]) and records the prompts it saw."""

    model = "fake-llm"

    def __init__(
        self, reply: str = "First-line agents include thiazide-like diuretics [1]."
    ) -> None:
        self.reply = reply
        self.fail = False
        self.calls: list[list[ChatMessage]] = []

    async def complete(self, messages: list[ChatMessage]) -> LLMCompletion:
        self.calls.append(messages)
        if self.fail:
            raise LLMError("The language model request failed.")
        return LLMCompletion(text=self.reply, model=self.model)

    async def close(self) -> None:
        pass
