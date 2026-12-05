import json
from dataclasses import dataclass
from pathlib import Path

import pytest

from app.evaluation import metrics as m
from app.evaluation.dataset import (
    EvalQuestion,
    RelevantDoc,
    load_questions,
    normalize,
    validate_gold,
)
from app.evaluation.runner import gate_sweep
from app.retrieval.models import ChunkRecord, RetrievedChunk

ROOT = Path(__file__).resolve().parents[2]


def chunk(text: str, filename: str = "a.pdf") -> ChunkRecord:
    return ChunkRecord(
        document_id=filename, chunk_index=0, text=text, section="S", page_start=1, page_end=1,
        filename=filename,
    )  # fmt: skip


def test_normalize_handles_pdf_typography() -> None:
    assert normalize("MD \u22123.43\u00a0mmol/mol") == "md -3.43 mmol/mol"
    assert normalize("\ufb01rst  choice\n50\u201370%") == "first choice 50-70%"


def test_relevance_requires_gold_document_and_evidence() -> None:
    q = EvalQuestion("q", "?", relevant=[RelevantDoc("a.pdf", ["reduced MACE by 14%"])])
    assert q.is_relevant(chunk("GLP-1RA reduced\nMACE by 14% (HR 0.86)"))
    assert not q.is_relevant(chunk("reduced MACE by 14%", filename="b.pdf"))
    assert not q.is_relevant(chunk("GLP-1RA reduced stroke"))


def test_ranking_metrics() -> None:
    rel = [False, True, False, True]
    assert m.hit_at_k(rel, 1) == 0.0 and m.hit_at_k(rel, 2) == 1.0
    assert m.reciprocal_rank(rel) == 0.5
    assert m.reciprocal_rank([False, False]) == 0.0
    assert m.precision_at_k(rel, 4) == 0.5
    assert m.doc_recall_at_k(["a", "b", "a"], {"a", "c"}, 3) == 0.5


def test_fact_recall_uses_alternatives() -> None:
    facts = [["50-70", "50 to 70"], ["insulin"]]
    assert m.fact_recall("Incretins account for 50\u201370% of secretion", facts) == 0.5
    assert m.fact_recall("50 to 70 percent of insulin release", facts) == 1.0
    assert m.fact_recall("anything", []) == 1.0
    assert (
        m.fact_recall("risk fell 14\u202f% (30\u202f%\u201360\u202f%)", [["14%"], ["30%-60%"]])
        == 1.0
    )


def test_percentile() -> None:
    assert m.percentile([5, 1, 3, 2, 4], 50) == 3
    assert m.percentile([1, 2, 3, 4, 100], 95) == 100
    assert m.percentile([], 50) == 0.0


def test_validate_gold_reports_missing_evidence_and_documents() -> None:
    questions = [
        EvalQuestion("ok", "?", relevant=[RelevantDoc("a.pdf", ["alpha beta"])]),
        EvalQuestion("bad", "?", relevant=[RelevantDoc("a.pdf", ["gamma"])]),
        EvalQuestion("gone", "?", relevant=[RelevantDoc("z.pdf", ["alpha"])]),
    ]
    problems = validate_gold(questions, [chunk("Alpha  Beta")])
    assert len(problems) == 2
    assert problems[0].startswith("bad:") and problems[1].startswith("gone:")


def test_load_questions_rejects_duplicates_and_missing_gold(tmp_path: Path) -> None:
    path = tmp_path / "q.json"
    path.write_text(json.dumps({"questions": [{"id": "a", "question": "?"}]}))
    with pytest.raises(ValueError, match="no relevant"):
        load_questions(path)
    path.write_text(
        json.dumps({"questions": [{"id": "a", "question": "?", "out_of_scope": True}] * 2})
    )
    with pytest.raises(ValueError, match="Duplicate"):
        load_questions(path)


def test_shipped_question_set_is_well_formed() -> None:
    questions = load_questions(ROOT / "evaluation" / "questions.json")
    assert sum(q.out_of_scope for q in questions) >= 5
    assert all(q.expected_facts for q in questions if not q.out_of_scope)


@dataclass
class _Result:
    chunks: list[RetrievedChunk]


class _ScoredRetriever:
    """Returns one passage per question with a preset reranker score."""

    def __init__(self, scores: dict[str, float]) -> None:
        self.scores = scores

    async def retrieve(self, query, mode, top_k, filters=None):
        return _Result([RetrievedChunk(chunk(f"evidence {query}"), score=self.scores[query])])


async def test_gate_sweep_recommends_lowest_safe_threshold_with_best_refusal() -> None:
    questions = [
        EvalQuestion("in1", "q1", relevant=[RelevantDoc("a.pdf", ["evidence"])]),
        EvalQuestion("in2", "q2", relevant=[RelevantDoc("a.pdf", ["evidence"])]),
        EvalQuestion("oos1", "q3", out_of_scope=True),
        EvalQuestion("oos2", "q4", out_of_scope=True),
    ]
    retriever = _ScoredRetriever({"q1": 5.0, "q2": 1.0, "q3": -6.0, "q4": 3.0})
    rows, recommended = await gate_sweep(retriever, questions, 3, [-8, -4, 0, 2])  # type: ignore[arg-type]
    by_t = {r.threshold: r for r in rows}
    assert by_t[-8].out_of_scope_gated == 0.0
    assert by_t[-4].out_of_scope_gated == 0.5 and by_t[-4].in_scope_gated == 0.0
    assert by_t[2].in_scope_gated == 0.5 and by_t[2].relevant_dropped == 0.5
    assert recommended == -4  # -4 and 0 tie on refusals; the lower one keeps more margin


async def test_report_round_trips_through_json() -> None:
    from app.evaluation.report import render_markdown
    from app.evaluation.runner import EvaluationReport, ModeSummary, RetrievalRow

    report = EvaluationReport(
        config={
            "timestamp": "t", "documents": 1, "chunks": 2, "in_scope": 1, "out_of_scope": 0,
            "chunk_size_tokens": 350, "chunk_overlap_tokens": 50, "dense_model": "d",
            "sparse_model": "s", "reranker_model": "r", "llm_model": "l", "candidate_k": 20,
        },
        retrieval=[
            ModeSummary("hybrid", 1, {1: 1.0, 3: 1.0, 5: 1.0, 10: 1.0}, 1.0, 0.2, 1, 1, 5, 6)
        ],
        retrieval_rows=[RetrievalRow("q", False, "hybrid", [True], ["a.pdf"], 0.5, 5)],
    )  # fmt: skip
    restored = EvaluationReport.from_dict(json.loads(json.dumps(report.to_dict())))
    assert restored == report
    assert "| `hybrid` | 100.0%" in render_markdown(restored)
