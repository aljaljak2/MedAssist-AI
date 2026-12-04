"""Cross-encoder reranking: scores (query, passage) pairs jointly, which is slower than vector
similarity but much better at judging whether a passage actually answers the question."""

from dataclasses import replace
from pathlib import Path
from typing import Protocol

from app.retrieval.models import RetrievedChunk


class Reranker(Protocol):
    def rerank(self, query: str, candidates: list[RetrievedChunk]) -> list[RetrievedChunk]: ...


class FastEmbedReranker:
    def __init__(self, model_name: str, cache_dir: Path | None = None) -> None:
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self._model = TextCrossEncoder(model_name, cache_dir=str(cache_dir) if cache_dir else None)

    def rerank(self, query: str, candidates: list[RetrievedChunk]) -> list[RetrievedChunk]:
        if not candidates:
            return []
        scores = list(self._model.rerank(query, [c.chunk.text for c in candidates], batch_size=16))
        rescored = [
            replace(c, score=float(s), scores={**c.scores, "rerank": float(s)})
            for c, s in zip(candidates, scores, strict=True)
        ]
        return sorted(rescored, key=lambda c: c.score, reverse=True)
