# MedAssist AI

Evidence-grounded medical knowledge assistant for healthcare professionals. Doctors upload
medical literature (guidelines, papers, systematic reviews) and ask questions in natural
language; answers are generated **only** from retrieved passages, with page-level citations
that are resolved by application code, never invented by the LLM.

> **Research support tool, not a clinical decision-maker.** It does not diagnose, prescribe or
> give individualized treatment advice, and must not be used with patient-identifiable data.

## Stack

| Concern | Choice |
|---|---|
| API | FastAPI, Pydantic v2, SQLAlchemy 2 (async), PostgreSQL |
| Vector store | Qdrant (dense + sparse BM25 vectors, RRF fusion) |
| Embeddings / reranking | fastembed (local ONNX on CPU): `bge-base-en-v1.5`, BM25, `ms-marco-MiniLM-L-12-v2` |
| LLM | Any OpenAI-compatible API: Groq free tier (`gpt-oss-120b`) by default, Ollama for fully local |
| PDF | PyMuPDF |
| UI | Streamlit |
| Tooling | uv, ruff, pytest, Docker Compose |

No LangChain: retrieval, reranking, prompting and citation handling are small explicit modules
behind interfaces, so each part is testable and swappable.

## Quick start

```bash
cp .env.example .env            # add LLM_API_KEY (free Groq key) or point to Ollama
uv sync --all-groups
docker compose up -d postgres qdrant
uv run python scripts/download_corpus.py   # CC BY evaluation corpus -> data/corpus/
uv run uvicorn app.main:app --reload       # http://localhost:8000/docs
uv run pytest
```

Ask a question (after documents are ingested):

```bash
curl -s localhost:8000/api/v1/ask -H 'Content-Type: application/json' \
  -d '{"question": "How does tirzepatide compare with GLP-1 receptor agonists for HbA1c?"}'
```

The response has `status` (`answered` or `insufficient_evidence`), the `answer` with `[n]`
markers, and `citations` resolved by the application to document, section and page. Answers
without at least one valid citation are withheld rather than returned unsupported.

Full stack in containers: `docker compose up --build` (API on :8000, UI on :8501).

_Work in progress: architecture, evaluation results and API examples will follow._
