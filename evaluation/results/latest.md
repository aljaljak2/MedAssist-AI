# Evaluation results

_Generated 2026-12-05 08:53 UTC by `scripts/evaluate.py`._

- Corpus: 10 documents, 319 chunks (chunk size 350 tokens, overlap 50)
- Questions: 30 answerable, 6 out of scope ([`evaluation/questions.json`](../questions.json))
- Models: dense `BAAI/bge-base-en-v1.5`, sparse `Qdrant/bm25`, reranker `Xenova/ms-marco-MiniLM-L-12-v2`, LLM `openai/gpt-oss-120b`
- Hybrid/rerank candidates: 20

A retrieved passage counts as relevant when it is from a gold document **and** contains one of the gold evidence strings, so scores are passage-level, not just document-level.

## Retrieval

| Mode | Hit@1 | Hit@3 | Hit@5 | Hit@10 | MRR | P@5 | Doc hit@5 | Doc recall@10 | p50 ms | p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `semantic` | 43.3% | 80.0% | 86.7% | 93.3% | 0.618 | 23.3% | 100.0% | 100.0% | 25 | 49 |
| `hybrid` | 60.0% | 86.7% | 96.7% | 96.7% | 0.742 | 23.3% | 100.0% | 100.0% | 26 | 45 |
| `hybrid_rerank` | 63.3% | 83.3% | 90.0% | 93.3% | 0.744 | 26.0% | 100.0% | 100.0% | 2470 | 2687 |

Questions with no relevant passage in the top 5:

- `semantic`: dpp4-safety, sex-cvd-per-10mmhg, age-at-diagnosis, t2d-heart-failure
- `hybrid`: t2d-heart-failure
- `hybrid_rerank`: cgm-rt-vs-is, older-prevalence, t2d-heart-failure

## Relevance gate (cross-encoder score threshold)

If the best reranked passage scores below the threshold, the question is refused without calling the LLM.

| Threshold | In-scope refused (bad) | Relevant passages dropped (bad) | Out-of-scope refused early (good) |
|---:|---:|---:|---:|
| -8 | 0.0% | 0.0% | 50.0% |
| -6 | 0.0% | 0.0% | 50.0% |
| -4 | 0.0% | 0.0% | 83.3% |
| -3 | 0.0% | 0.0% | 83.3% |
| -2 | 0.0% | 0.0% | 83.3% |
| -1 | 0.0% | 0.0% | 83.3% |
| 0 | 0.0% | 0.0% | 83.3% |
| 1 | 0.0% | 0.0% | 83.3% |
| 2 | 0.0% | 4.8% | 100.0% |

Recommended `MIN_RERANK_SCORE`: **-4**: the lowest threshold with the best early refusal rate that loses no in-scope question or relevant passage on this set (lowest, to keep a safety margin for unseen questions).

## Answer generation (`hybrid_rerank`, `openai/gpt-oss-120b`)

| Metric | Value |
|---|---:|
| Answerable questions answered | 100.0% (30) |
| Out-of-scope questions refused | 100.0% (6) |
| Expected facts present in answer | 96.7% |
| Citations pointing to a gold document | 99.2% |
| Citations to a passage containing gold evidence | 65.4% |
| End-to-end latency p50 / p95 | 4.0s / 5.4s |
| Provider errors | 0 |

Fact recall is a string check on key numbers and terms, so it is a lower bound (a correct paraphrase can miss it). The last citation row is strict: a cited passage can support the answer without containing the exact gold evidence string.

### Cases to review

- `cgm-rt-vs-is`: fact recall 0.0%; no cited passage contains the gold evidence (check faithfulness)
- `t2d-heart-failure`: no cited passage contains the gold evidence (check faithfulness)
