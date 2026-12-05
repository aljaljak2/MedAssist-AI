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
| UI | Streamlit (custom theme), Altair |
| Tooling | uv, ruff, pytest, Docker Compose |

No LangChain: retrieval, reranking, prompting and citation handling are small explicit modules
behind interfaces, so each part is testable and swappable.

## Quick start

### Run everything with Docker

```bash
cp .env.example .env                          # add LLM_API_KEY (free Groq key) or point to Ollama
docker compose up -d --build                  # Postgres, Qdrant, API (:8000), UI (:8501)
uv run python scripts/download_corpus.py      # CC BY corpus -> data/corpus/ (10 PDFs)
uv run python scripts/ingest_corpus.py        # upload through the API and wait until indexed
```

Open http://localhost:8501 for the UI or http://localhost:8000/docs for the API. The first
start downloads ~0.5 GB of embedding and reranker models into `data/models/` (cached for
later runs), so the API can take a few minutes to become healthy. All services restart
automatically; data lives in named volumes and survives `docker compose down` (add `-v` to
wipe it).

### Local development

```bash
uv sync --all-groups
docker compose up -d postgres qdrant
uv run uvicorn app.main:app --reload          # http://localhost:8000/docs
uv run streamlit run frontend/streamlit_app.py
uv run pytest                                 # no services, models or API keys needed
```

### Ask a question

```bash
curl -s localhost:8000/api/v1/ask -H 'Content-Type: application/json' \
  -d '{"question": "How does tirzepatide compare with GLP-1 receptor agonists for HbA1c?"}'
```

The response has `status` (`answered` or `insufficient_evidence`), the `answer` with `[n]`
markers, and `citations` resolved by the application to document, section and page. Answers
without at least one valid citation are withheld rather than returned unsupported.

### Troubleshooting

- **`cannot stop container: permission denied` with snap Docker on Ubuntu**: the Docker snap
  (29.8) and AppArmor 5 disagree about signal permissions, so Docker cannot stop or recreate
  running containers (seen on Ubuntu 26.04; not specific to this project, and a daemon restart
  does not fix it). Docker's official apt packages do not have this problem. With the snap, a
  service can still be stopped gracefully from inside its own container:
  `docker update --restart=no <container> && docker exec <container> kill -TERM 1`.
  Do not use `aa-remove-unknown` on snap systems: it unloads every snap's AppArmor profile.

## Web UI

```bash
uv run streamlit run frontend/streamlit_app.py   # http://localhost:8501 (API must be running)
```

![Ask: a grounded answer with page-level citations](docs/screenshots/ask.png)

- **Ask**: answers render with numbered citation chips that jump to source cards (title,
  authors, journal, section, page, DOI) with the exact cited passage. When the evidence is
  insufficient the UI says so instead of showing an answer. Links like `/?q=<question>` are
  shareable and re-run the question.
- **Library**: upload PDFs, watch processing status update live, remove documents.
- **Evaluation**: the latest evaluation run, with retrieval modes compared on one chart.

The UI is a separate client of the public API (`frontend/` never imports `app/`). LLM output
and document text are treated as untrusted: they are HTML-escaped before any formatting, so
neither can inject markup into the page.

| Library | Evaluation |
|---|---|
| ![Library](docs/screenshots/library.png) | ![Evaluation](docs/screenshots/evaluation.png) |

## Evaluation

30 answerable questions over all 10 corpus documents (one spans two documents) plus 6
out-of-scope questions, with gold evidence strings checked against the index before every run
([`evaluation/questions.json`](evaluation/questions.json)). A retrieved passage counts as
relevant only if it is from a gold document **and** contains gold evidence, so the scores are
passage-level. Full report: [`evaluation/results/latest.md`](evaluation/results/latest.md).

| Retrieval mode | Hit@1 | Hit@5 | MRR | p50 latency (CPU) |
|---|---:|---:|---:|---:|
| `semantic` (dense) | 43.3% | 86.7% | 0.618 | 25 ms |
| `hybrid` (dense + BM25, RRF) | 60.0% | **96.7%** | 0.742 | 26 ms |
| `hybrid_rerank` (+ cross-encoder) | **63.3%** | 90.0% | **0.744** | 2.5 s |

End to end (`hybrid_rerank`, `gpt-oss-120b`): **100%** of answerable questions answered,
**100%** of out-of-scope questions refused (5 of 6 by the relevance gate before any LLM call),
**96.7%** of expected key facts present, **99.2%** of citations point to a gold document,
p50 latency 4.0 s.

What the evaluation showed:

- **Hybrid search is the biggest win**: BM25 catches exact terms (drug names, trial acronyms,
  numbers) that dense embeddings blur, lifting MRR from 0.62 to 0.74 at no latency cost.
- **The general-domain reranker helps the top result but not recall**, and costs ~2.5 s on CPU.
  Its scores are still valuable as a calibrated relevance gate (`MIN_RERANK_SCORE=-4`, chosen
  from a threshold sweep with no in-scope loss on this set).
- **Remaining failures come from retrieval, and show up as unfaithful citations.** For
  `t2d-heart-failure` the right passage was not retrieved; the model answered correctly
  (SGLT2 inhibitors) but cited a passage making that claim about CKD. Fact checks alone would
  miss this, so the report flags every answer whose citations contain no gold evidence.
- **The eval caught a real bug**: gpt-oss sometimes cites in its native `【1†L9-L12】` format,
  which the citation parser originally ignored, so correct answers were being withheld.

Reproduce (needs the ingested corpus; generation takes ~20 min on the Groq free tier):

```bash
uv run python scripts/evaluate.py                # retrieval + gate sweep, no LLM calls
uv run python scripts/evaluate.py --generation   # + end-to-end answers
```

Limitations: 30 questions written by the developer from the corpus, so absolute numbers are
optimistic and differences between modes of a few points are within noise. Fact recall is a
string check, not a judgment of correctness.

_Work in progress: architecture diagram will follow._
