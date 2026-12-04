"""Embedding providers behind small protocols so models can be swapped (or faked in tests).

fastembed runs ONNX models on CPU in-process: no GPU, no API key, no extra service.
Calls are synchronous and CPU-bound; async callers wrap them in ``asyncio.to_thread``.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


@dataclass(frozen=True)
class SparseVector:
    indices: list[int]
    values: list[float]


class DenseEmbedder(Protocol):
    dim: int

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...


class SparseEmbedder(Protocol):
    def embed_documents(self, texts: list[str]) -> list[SparseVector]: ...
    def embed_query(self, text: str) -> SparseVector: ...


class FastEmbedDense:
    def __init__(self, model_name: str, cache_dir: Path | None = None) -> None:
        from fastembed import TextEmbedding

        self._model = TextEmbedding(model_name, cache_dir=str(cache_dir) if cache_dir else None)
        self.dim = len(next(iter(self._model.embed(["dimension probe"]))))

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [v.tolist() for v in self._model.embed(texts, batch_size=32)]

    def embed_query(self, text: str) -> list[float]:
        return next(iter(self._model.query_embed(text))).tolist()


class FastEmbedSparse:
    """BM25 term weights; IDF is applied by Qdrant at query time (Modifier.IDF)."""

    def __init__(self, model_name: str = "Qdrant/bm25", cache_dir: Path | None = None) -> None:
        from fastembed import SparseTextEmbedding

        self._model = SparseTextEmbedding(
            model_name, cache_dir=str(cache_dir) if cache_dir else None
        )

    def embed_documents(self, texts: list[str]) -> list[SparseVector]:
        return [
            SparseVector(v.indices.tolist(), v.values.tolist())
            for v in self._model.embed(texts, batch_size=64)
        ]

    def embed_query(self, text: str) -> SparseVector:
        v = next(iter(self._model.query_embed(text)))
        return SparseVector(v.indices.tolist(), v.values.tolist())
