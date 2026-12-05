"""Application configuration loaded from environment variables (and an optional .env file)."""

from enum import StrEnum
from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class RetrievalMode(StrEnum):
    """Retrieval strategies, selectable per request and compared in the evaluation."""

    SEMANTIC = "semantic"
    HYBRID = "hybrid"
    HYBRID_RERANK = "hybrid_rerank"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # --- App ---
    app_name: str = "MedAssist AI"
    environment: str = "development"
    log_level: str = "INFO"
    log_json: bool = False

    # --- Storage ---
    database_url: str = "postgresql+asyncpg://medassist:medassist@localhost:5432/medassist"
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "medassist_chunks"
    upload_dir: Path = Path("data/uploads")
    max_upload_mb: int = 30

    # --- LLM (any OpenAI-compatible API: Groq, Ollama, OpenAI, ...) ---
    llm_base_url: str = "https://api.groq.com/openai/v1"
    llm_api_key: SecretStr = SecretStr("")
    llm_model: str = "openai/gpt-oss-120b"
    llm_temperature: float = 0.0
    llm_max_tokens: int = 1200
    llm_timeout_s: float = 60.0

    # --- Embeddings / reranking (local, CPU, via fastembed) ---
    dense_model: str = "BAAI/bge-base-en-v1.5"
    sparse_model: str = "Qdrant/bm25"
    reranker_model: str = "Xenova/ms-marco-MiniLM-L-12-v2"
    embedding_cache_dir: Path | None = Path("data/models")
    crossref_enabled: bool = True

    # --- Chunking ---
    chunk_size_tokens: int = 350
    chunk_overlap_tokens: int = 50
    ingestion_concurrency: int = Field(default=1, ge=1, le=8)

    # --- Retrieval ---
    retrieval_mode: RetrievalMode = RetrievalMode.HYBRID_RERANK
    top_k: int = Field(default=6, ge=1, le=30)
    candidate_k: int = Field(default=20, ge=1, le=100)
    # Cross-encoder score below which a passage is not shown to the LLM (hybrid_rerank only).
    # -4.0 comes from the gate sweep in evaluation/results/latest.md; None disables the gate.
    # The answer is still withheld if the model cannot cite anything.
    min_rerank_score: float | None = -4.0

    # --- Public demo (off by default; see docs/DEPLOY.md) ---
    # Requests carrying this token in X-Admin-Token bypass demo limits, and their uploads are
    # protected: part of the core corpus that visitors cannot delete. Empty disables admin.
    admin_token: SecretStr = SecretStr("")
    public_demo: bool = False
    demo_ask_per_ip_per_hour: int = Field(default=20, ge=1)
    # Shared daily budget for /ask; keeps headroom under the LLM provider's free-tier quota.
    demo_ask_per_day: int = Field(default=600, ge=1)
    demo_uploads_per_ip_per_day: int = Field(default=3, ge=0)
    demo_max_visitor_documents: int = Field(default=20, ge=0)
    demo_upload_ttl_hours: float = Field(default=24, gt=0)


@lru_cache
def get_settings() -> Settings:
    return Settings()
