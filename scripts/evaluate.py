"""Evaluate retrieval modes and grounded answering against the gold question set.

Usage:
    uv run python scripts/evaluate.py                    # retrieval + gate sweep (no LLM calls)
    uv run python scripts/evaluate.py --generation       # + end-to-end answers (uses the LLM)
    uv run python scripts/evaluate.py --render-only      # rescore saved answers, rebuild latest.md

Writes evaluation/results/latest.json (gitignored, full per-question detail) and
evaluation/results/latest.md (committed summary). Requires Qdrant with the corpus ingested.
"""

import argparse
import asyncio
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.api.container import build_services  # noqa: E402
from app.core.config import RetrievalMode, get_settings  # noqa: E402
from app.core.logging import configure_logging  # noqa: E402
from app.evaluation.dataset import load_questions, validate_gold  # noqa: E402
from app.evaluation.report import render_markdown  # noqa: E402
from app.evaluation.runner import (  # noqa: E402
    EvaluationReport,
    evaluate_generation,
    evaluate_retrieval,
    gate_sweep,
    rescore_facts,
)

QUESTIONS = ROOT / "evaluation" / "questions.json"
RESULTS = ROOT / "evaluation" / "results"
GATE_THRESHOLDS = [-8.0, -6.0, -4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0]


def write_report(report: EvaluationReport) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "latest.json").write_text(json.dumps(report.to_dict(), indent=2))
    markdown = render_markdown(report)
    (RESULTS / "latest.md").write_text(markdown)
    print(markdown)


async def run(args: argparse.Namespace) -> int:
    if args.render_only:
        report = EvaluationReport.from_dict(json.loads((RESULTS / "latest.json").read_text()))
        rescore_facts(report, load_questions(QUESTIONS))
        write_report(report)
        return 0
    settings = get_settings()
    configure_logging(args.log_level)
    questions = load_questions(QUESTIONS)
    if args.only:
        questions = [q for q in questions if q.id in set(args.only.split(","))]

    services = await build_services(settings)
    try:
        chunks = await services.vector_store.scroll_all()
        problems = validate_gold(questions, chunks)
        if problems:
            print("Gold set does not match the index (ingest the corpus first?):")
            print("\n".join(f"  - {p}" for p in problems))
            return 1

        modes = [RetrievalMode(m) for m in args.modes.split(",")]
        summaries, rows = await evaluate_retrieval(services.retriever, questions, modes)
        gate, recommended = await gate_sweep(
            services.retriever, questions, settings.top_k, GATE_THRESHOLDS
        )
        report = EvaluationReport(
            config={
                "timestamp": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
                "documents": len({c.document_id for c in chunks}),
                "chunks": len(chunks),
                "in_scope": sum(not q.out_of_scope for q in questions),
                "out_of_scope": sum(q.out_of_scope for q in questions),
                "chunk_size_tokens": settings.chunk_size_tokens,
                "chunk_overlap_tokens": settings.chunk_overlap_tokens,
                "dense_model": settings.dense_model,
                "sparse_model": settings.sparse_model,
                "reranker_model": settings.reranker_model,
                "llm_model": settings.llm_model,
                "candidate_k": settings.candidate_k,
                "top_k": settings.top_k,
                "min_rerank_score": settings.min_rerank_score,
            },
            retrieval=summaries,
            retrieval_rows=rows,
            gate=gate,
            recommended_gate=recommended,
        )
        if args.generation:
            report.generation, report.generation_rows = await evaluate_generation(
                services.answer_service,
                questions,
                RetrievalMode(args.generation_mode),
                settings.top_k,
                min_interval_s=args.llm_interval,
            )
    finally:
        await services.close()

    write_report(report)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--modes", default="semantic,hybrid,hybrid_rerank")
    parser.add_argument("--generation", action="store_true", help="also evaluate answers (LLM)")
    parser.add_argument("--generation-mode", default="hybrid_rerank")
    parser.add_argument(
        "--llm-interval",
        type=float,
        default=30.0,
        help="minimum seconds between LLM calls (Groq free tier: ~8k tokens/min)",
    )
    parser.add_argument("--only", help="comma-separated question ids")
    parser.add_argument(
        "--render-only",
        action="store_true",
        help="rescore saved answers and re-render latest.md (no model calls)",
    )
    parser.add_argument("--log-level", default="WARNING")
    return asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    sys.exit(main())
