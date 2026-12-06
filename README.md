# MedAssist AI

Evidence-grounded medical knowledge assistant for healthcare professionals. Doctors upload
medical literature (guidelines, papers, systematic reviews) and ask questions in natural
language; answers are generated **only** from retrieved passages, with page-level citations
that are resolved by application code, never invented by the LLM.

> **Research support tool, not a clinical decision-maker.** It does not diagnose, prescribe or
> give individualized treatment advice, and must not be used with patient-identifiable data.

![MedAssist AI demo: asking a clinical question, a grounded answer with page-level citations, the cited source passage, and the evaluation results](docs/demo.gif)

## Stack

| Concern | Choice |
|---|---|
| API | FastAPI, Pydantic v2, SQLAlchemy 2 (async), PostgreSQL |
| Vector store | Qdrant (dense + sparse BM25 vectors, RRF fusion) |
| Embeddings / reranking | fastembed (local ONNX on CPU): `bge-base-en-v1.5`, BM25, `ms-marco-MiniLM-L-12-v2` |
| LLM | Any OpenAI-compatible API: Groq free tier (`gpt-oss-120b`) by default, Ollama for fully local |
| PDF | PyMuPDF |
| UI | Streamlit (custom theme), Altair |
| Tooling | uv, ruff, mypy, pytest, Docker Compose, GitHub Actions CI |

No LangChain: retrieval, reranking, prompting and citation handling are small explicit modules
behind interfaces, so each part is testable and swappable.

## Architecture

```mermaid
flowchart LR
    UI["Streamlit UI<br/>Ask · Library · Evaluation"] -->|HTTP| API["FastAPI<br/>/api/v1"]

    subgraph ingest["Ingestion (background task)"]
        direction TB
        P1["Parse PDF<br/>PyMuPDF, per page"] --> P2["Metadata<br/>PDF info + Crossref DOI"]
        P2 --> P3["Classify<br/>guideline · review · research"]
        P3 --> P4["Section-aware chunking<br/>350 tokens, 50 overlap, page spans"]
        P4 --> P5["Embed<br/>bge-base dense + BM25 sparse"]
    end

    subgraph answer["Question answering"]
        direction TB
        Q1["Embed question<br/>dense + sparse"] --> Q2["Hybrid search<br/>RRF fusion, 20 candidates"]
        Q2 --> Q3["Rerank<br/>cross-encoder"]
        Q3 --> Q4{"Relevance gate<br/>best score ≥ -4?"}
        Q4 -->|no| R1["insufficient_evidence<br/>no LLM call"]
        Q4 -->|yes| Q5["LLM on numbered passages<br/>Groq gpt-oss-120b"]
        Q5 --> Q6{"Valid citations?"}
        Q6 -->|no| R1
        Q6 -->|yes| R2["answered<br/>citations resolved to doc, section, page"]
    end

    API -->|"upload: 202 Accepted"| ingest
    API -->|ask| answer
    API <--> PG[("PostgreSQL<br/>documents, status, metadata")]
    P5 --> QD[("Qdrant<br/>dense + sparse vectors, payload")]
    Q2 <--> QD

    classDef client fill:#193238,stroke:#193238,color:#FFFFFF
    classDef api fill:#176B6B,stroke:#145A5A,color:#FFFFFF
    classDef step fill:#DCEFF1,stroke:#2F8F8B,color:#193238
    classDef gate fill:#FFF4D6,stroke:#B7791F,color:#5C3D00
    classDef ok fill:#D8F0E3,stroke:#2F855A,color:#1C4532
    classDef refuse fill:#FBE3E1,stroke:#C0504D,color:#63171B
    classDef store fill:#145A5A,stroke:#0E4444,color:#FFFFFF
    class UI client
    class API api
    class P1,P2,P3,P4,P5,Q1,Q2,Q3,Q5 step
    class Q4,Q6 gate
    class R2 ok
    class R1 refuse
    class PG,QD store
    style ingest fill:transparent,stroke:#2F8F8B,stroke-width:2px
    style answer fill:transparent,stroke:#2F8F8B,stroke-width:2px
    linkStyle default stroke:#7A8F94,stroke-width:1.5px
```

Light teal: processing steps · amber: checks that can stop an answer · green / red:
outcomes · dark teal: services and data stores.

**Ingestion.** An upload is validated (PDF only, 30 MB limit), deduplicated by SHA-256 (a
repeat returns `409`), stored, and answered with `202 Accepted`. Processing runs in the
background and moves the document through `pending → processing → ready | failed`, which the
Library page shows live. Chunks never cross a section boundary and record the pages they
span, so every citation can point to an exact page. Point ids are deterministic, so
re-ingesting a document overwrites its vectors instead of duplicating them.

**Answering.** The question is searched with dense and BM25 vectors in one Qdrant query
(Reciprocal Rank Fusion server-side), the 20 candidates are reranked by a cross-encoder, and
the top passages go to the LLM as numbered, untrusted sources. The model cites them as `[n]`;
application code maps each number back to the document, section and page. The LLM never
writes a reference itself.

**Design decisions**

- **Withhold rather than guess.** An answer with no valid citation is not returned, and a
  model that declines (`INSUFFICIENT_EVIDENCE`) is respected. For a clinical audience a clear
  "not enough evidence" is safer than a fluent unsupported answer.
- **Relevance gate before the LLM.** If the best reranked passage scores below `-4`, the
  question is refused without an LLM call. The threshold comes from a sweep on the evaluation
  set: it refuses 5 of 6 out-of-scope questions and no in-scope ones, and saves rate-limited
  LLM calls.
- **Hybrid search by default.** The evaluation showed BM25 adds the exact terms dense
  embeddings blur (drug names, trial acronyms, numbers): MRR 0.62 → 0.74 at no latency cost.
- **Zero running cost.** Embeddings and reranking run locally on CPU (ONNX via fastembed); the
  LLM is any OpenAI-compatible endpoint, Groq's free tier by default or Ollama fully offline.
- **No framework.** Retrieval, prompting and citation handling are small modules behind
  interfaces, tested with fakes: the 90+ tests need no services, models or API keys.
- **Untrusted text stays untrusted.** Passages are wrapped as data in the prompt (with an
  instruction to ignore directions inside them), and LLM output and document text are
  HTML-escaped in the UI before any formatting.

### Project layout

```
app/
  api/          FastAPI routes, error envelope, dependency container
  ingestion/    PDF parsing, metadata, classification, chunking, pipeline
  retrieval/    embeddings, Qdrant store, reranker, retriever (3 modes)
  generation/   LLM client, prompts, citation parsing, answer service
  evaluation/   gold dataset, metrics, runner, Markdown report
  db/ services/ schemas/ core/
frontend/       Streamlit UI (a separate client of the API, never imports app/)
scripts/        download_corpus, ingest_corpus, evaluate
evaluation/     questions.json and the latest results
tests/          unit + integration (in-memory Qdrant, SQLite, fake models and LLM)
```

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

### Public deployment

[`docs/DEPLOY.md`](docs/DEPLOY.md) deploys the stack for free on an Oracle Cloud Always Free
server with HTTPS on a DuckDNS subdomain (`docker-compose.prod.yml` + Caddy). The public demo
mode protects the core corpus from deletion, lets visitors upload documents that expire after
24 hours, and rate-limits questions so the free LLM quota cannot be exhausted. Only Caddy is
exposed to the internet.

### Troubleshooting

- **`cannot stop container: permission denied` with snap Docker on Ubuntu**: the Docker snap
  (29.8) and AppArmor 5 disagree about signal permissions, so Docker cannot stop or recreate
  running containers (seen on Ubuntu 26.04; not specific to this project, and a daemon restart
  does not fix it). Docker's official apt packages do not have this problem. With the snap, a
  service can still be stopped gracefully from inside its own container:
  `docker update --restart=no <container> && docker exec <container> sh -c 'kill -TERM 1'`
  (through the shell, because slim images have no `kill` program). If a failed
  `docker compose up` left a container named `<id>_<name>` in the Created state, remove it
  with `docker rm` before retrying.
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

## License

The code is released under the [MIT License](LICENSE) © 2026 Ali Ljaljak. The evaluation corpus
is not part of this repository: the papers are downloaded separately and keep their own
Creative Commons (CC BY) licenses.
