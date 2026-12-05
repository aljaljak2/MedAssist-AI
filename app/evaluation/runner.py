"""Evaluation runs: retrieval quality per mode, end-to-end answer quality, relevance-gate sweep.

Retrieval is scored without the LLM (fast, free, deterministic). Generation is scored on one
mode, paced to respect free-tier rate limits.
"""

import asyncio
import time
from dataclasses import asdict, dataclass, field

from app.core.config import RetrievalMode
from app.core.logging import get_logger
from app.evaluation import metrics as m
from app.evaluation.dataset import EvalQuestion
from app.generation.answer_service import AnswerService, AnswerStatus
from app.generation.llm import LLMError
from app.retrieval.retriever import Retriever

log = get_logger(__name__)

K_VALUES = (1, 3, 5, 10)


@dataclass
class RetrievalRow:
    question_id: str
    out_of_scope: bool
    mode: str
    relevance: list[bool]
    files: list[str]
    top_score: float | None
    latency_ms: int


@dataclass
class ModeSummary:
    mode: str
    questions: int
    hit_at: dict[int, float]
    mrr: float
    precision_at_5: float
    doc_hit_at_5: float
    doc_recall_at_10: float
    latency_p50_ms: float
    latency_p95_ms: float


@dataclass
class GenerationRow:
    question_id: str
    out_of_scope: bool
    status: str
    reason: str | None
    answer: str
    fact_recall: float | None
    citations: int
    citation_doc_precision: float | None  # cited passages from a gold document
    citation_support: float | None  # cited passages that contain gold evidence
    latency_ms: int
    error: str | None = None


@dataclass
class GenerationSummary:
    mode: str
    model: str | None
    in_scope: int
    out_of_scope: int
    answer_rate: float  # in-scope questions answered
    correct_refusal_rate: float  # out-of-scope questions withheld
    fact_recall: float  # mean over answered in-scope questions
    citation_doc_precision: float
    citation_support: float
    latency_p50_ms: float
    latency_p95_ms: float
    errors: int


@dataclass
class GateRow:
    threshold: float
    in_scope_gated: float  # share of in-scope questions that would be refused (bad)
    relevant_dropped: float  # share of relevant top-k passages the gate would remove (bad)
    out_of_scope_gated: float  # share of out-of-scope questions refused before the LLM (good)


@dataclass
class EvaluationReport:
    config: dict
    retrieval: list[ModeSummary]
    retrieval_rows: list[RetrievalRow]
    gate: list[GateRow] = field(default_factory=list)
    recommended_gate: float | None = None
    generation: GenerationSummary | None = None
    generation_rows: list[GenerationRow] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "EvaluationReport":
        """Rebuild a saved report, e.g. to re-render Markdown without re-running the LLM."""
        retrieval = []
        for s in data["retrieval"]:
            s = {**s, "hit_at": {int(k): v for k, v in s["hit_at"].items()}}  # JSON keys are str
            retrieval.append(ModeSummary(**s))
        generation = data.get("generation")
        return cls(
            config=data["config"],
            retrieval=retrieval,
            retrieval_rows=[RetrievalRow(**r) for r in data["retrieval_rows"]],
            gate=[GateRow(**g) for g in data.get("gate", [])],
            recommended_gate=data.get("recommended_gate"),
            generation=GenerationSummary(**generation) if generation else None,
            generation_rows=[GenerationRow(**r) for r in data.get("generation_rows", [])],
        )


async def evaluate_retrieval(
    retriever: Retriever, questions: list[EvalQuestion], modes: list[RetrievalMode], k: int = 10
) -> tuple[list[ModeSummary], list[RetrievalRow]]:
    rows: list[RetrievalRow] = []
    summaries: list[ModeSummary] = []
    for mode in modes:
        mode_rows: list[RetrievalRow] = []
        for q in questions:
            result = await retriever.retrieve(q.question, mode, k)
            mode_rows.append(
                RetrievalRow(
                    question_id=q.id,
                    out_of_scope=q.out_of_scope,
                    mode=mode.value,
                    relevance=[q.is_relevant(h.chunk) for h in result.chunks],
                    files=[h.chunk.filename for h in result.chunks],
                    top_score=result.chunks[0].score if result.chunks else None,
                    latency_ms=result.latency_ms,
                )
            )
        rows.extend(mode_rows)
        by_id = {q.id: q for q in questions}
        scored = [r for r in mode_rows if not r.out_of_scope]
        latencies = [float(r.latency_ms) for r in mode_rows]
        summaries.append(
            ModeSummary(
                mode=mode.value,
                questions=len(scored),
                hit_at={
                    kk: m.mean([m.hit_at_k(r.relevance, kk) for r in scored]) for kk in K_VALUES
                },
                mrr=m.mean([m.reciprocal_rank(r.relevance) for r in scored]),
                precision_at_5=m.mean([m.precision_at_k(r.relevance, 5) for r in scored]),
                doc_hit_at_5=m.mean(
                    [
                        float(bool(by_id[r.question_id].gold_filenames & set(r.files[:5])))
                        for r in scored
                    ]
                ),
                doc_recall_at_10=m.mean(
                    [
                        m.doc_recall_at_k(r.files, by_id[r.question_id].gold_filenames, 10)
                        for r in scored
                    ]
                ),
                latency_p50_ms=m.percentile(latencies, 50),
                latency_p95_ms=m.percentile(latencies, 95),
            )
        )
        log.info("eval_retrieval_mode_done", mode=mode.value, mrr=round(summaries[-1].mrr, 3))
    return summaries, rows


async def gate_sweep(
    retriever: Retriever,
    questions: list[EvalQuestion],
    top_k: int,
    thresholds: list[float],
) -> tuple[list[GateRow], float | None]:
    """How a cross-encoder score threshold would trade false refusals against skipped LLM calls.

    Recommends the *lowest* threshold that reaches the best early refusal of out-of-scope
    questions while refusing no in-scope question and dropping no relevant passage. Picking the
    lowest such value keeps the widest safety margin for unseen questions.
    """
    scored: list[tuple[EvalQuestion, list[tuple[float, bool]]]] = []
    for q in questions:
        result = await retriever.retrieve(q.question, RetrievalMode.HYBRID_RERANK, top_k)
        scored.append((q, [(h.score, q.is_relevant(h.chunk)) for h in result.chunks]))

    in_scope = [(q, s) for q, s in scored if not q.out_of_scope]
    oos = [(q, s) for q, s in scored if q.out_of_scope]
    relevant_total = sum(rel for _, s in in_scope for _, rel in s) or 1

    rows: list[GateRow] = []
    for t in thresholds:
        rows.append(
            GateRow(
                threshold=t,
                in_scope_gated=m.mean([float(all(sc < t for sc, _ in s)) for _, s in in_scope]),
                relevant_dropped=sum(rel and sc < t for _, s in in_scope for sc, rel in s)
                / relevant_total,
                out_of_scope_gated=m.mean([float(all(sc < t for sc, _ in s)) for _, s in oos]),
            )
        )
    safe = [r for r in rows if r.in_scope_gated == 0 and r.relevant_dropped == 0]
    best = max((r.out_of_scope_gated for r in safe), default=0.0)
    useful = [r for r in safe if r.out_of_scope_gated == best and best > 0]
    recommended = min(r.threshold for r in useful) if useful else None
    return rows, recommended


async def evaluate_generation(
    service: AnswerService,
    questions: list[EvalQuestion],
    mode: RetrievalMode,
    top_k: int,
    min_interval_s: float = 0.0,
) -> tuple[GenerationSummary, list[GenerationRow]]:
    rows: list[GenerationRow] = []
    model: str | None = None
    last_llm_call = 0.0
    for i, q in enumerate(questions, start=1):
        wait = min_interval_s - (time.monotonic() - last_llm_call)
        if wait > 0:
            await asyncio.sleep(wait)
        start = time.perf_counter()
        try:
            result = await service.answer(q.question, mode, top_k)
        except LLMError as exc:
            last_llm_call = time.monotonic()
            rows.append(
                GenerationRow(
                    q.id, q.out_of_scope, "error", None, "", None, 0, None, None, 0, str(exc)
                )
            )
            log.warning("eval_generation_error", question=q.id, error=str(exc))
            continue
        if result.generation_ms:
            last_llm_call = time.monotonic()
        model = result.model or model
        answered = result.status is AnswerStatus.ANSWERED
        cited = [c.hit.chunk for c in result.citations]
        rows.append(
            GenerationRow(
                question_id=q.id,
                out_of_scope=q.out_of_scope,
                status=result.status.value,
                reason=result.reason,
                answer=result.answer,
                fact_recall=m.fact_recall(result.answer, q.expected_facts)
                if answered and not q.out_of_scope
                else None,
                citations=len(cited),
                citation_doc_precision=m.mean(
                    [float(c.filename in q.gold_filenames) for c in cited]
                )
                if cited and not q.out_of_scope
                else None,
                citation_support=m.mean([float(q.is_relevant(c)) for c in cited])
                if cited and not q.out_of_scope
                else None,
                latency_ms=round((time.perf_counter() - start) * 1000),
            )
        )
        log.info(
            "eval_generation_progress", done=i, total=len(questions), status=result.status.value
        )

    in_rows = [r for r in rows if not r.out_of_scope]
    oos_rows = [r for r in rows if r.out_of_scope]
    answered_rows = [r for r in in_rows if r.status == AnswerStatus.ANSWERED.value]
    ok_rows = [r for r in rows if r.status != "error"]
    summary = GenerationSummary(
        mode=mode.value,
        model=model,
        in_scope=len(in_rows),
        out_of_scope=len(oos_rows),
        answer_rate=m.mean([float(r.status == AnswerStatus.ANSWERED.value) for r in in_rows]),
        correct_refusal_rate=m.mean(
            [float(r.status == AnswerStatus.INSUFFICIENT_EVIDENCE.value) for r in oos_rows]
        ),
        fact_recall=m.mean([r.fact_recall for r in answered_rows if r.fact_recall is not None]),
        citation_doc_precision=m.mean(
            [
                r.citation_doc_precision
                for r in answered_rows
                if r.citation_doc_precision is not None
            ]
        ),
        citation_support=m.mean(
            [r.citation_support for r in answered_rows if r.citation_support is not None]
        ),
        latency_p50_ms=m.percentile([float(r.latency_ms) for r in ok_rows], 50),
        latency_p95_ms=m.percentile([float(r.latency_ms) for r in ok_rows], 95),
        errors=len(rows) - len(ok_rows),
    )
    return summary, rows


def rescore_facts(report: EvaluationReport, questions: list[EvalQuestion]) -> None:
    """Recompute fact recall from saved answers (after a metric or gold fix, without the LLM)."""
    if report.generation is None:
        return
    by_id = {q.id: q for q in questions}
    for row in report.generation_rows:
        q = by_id.get(row.question_id)
        if q and row.fact_recall is not None:
            row.fact_recall = m.fact_recall(row.answer, q.expected_facts)
    report.generation.fact_recall = m.mean(
        [r.fact_recall for r in report.generation_rows if r.fact_recall is not None]
    )
