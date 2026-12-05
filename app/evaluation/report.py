"""Render an EvaluationReport as Markdown (committed to the repo, linked from the README)."""

from app.evaluation.runner import K_VALUES, EvaluationReport, GenerationRow


def _pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def render_markdown(report: EvaluationReport) -> str:
    cfg = report.config
    lines = [
        "# Evaluation results",
        "",
        f"_Generated {cfg['timestamp']} by `scripts/evaluate.py`._",
        "",
        f"- Corpus: {cfg['documents']} documents, {cfg['chunks']} chunks "
        f"(chunk size {cfg['chunk_size_tokens']} tokens, overlap {cfg['chunk_overlap_tokens']})",
        f"- Questions: {cfg['in_scope']} answerable, {cfg['out_of_scope']} out of scope "
        "([`evaluation/questions.json`](../questions.json))",
        f"- Models: dense `{cfg['dense_model']}`, sparse `{cfg['sparse_model']}`, "
        f"reranker `{cfg['reranker_model']}`, LLM `{cfg['llm_model']}`",
        f"- Hybrid/rerank candidates: {cfg['candidate_k']}",
        "",
        "A retrieved passage counts as relevant when it is from a gold document **and** contains "
        "one of the gold evidence strings, so scores are passage-level, not just document-level.",
        "",
        "## Retrieval",
        "",
        "| Mode | "
        + " | ".join(f"Hit@{k}" for k in K_VALUES)
        + " | MRR | P@5 | Doc hit@5 | Doc recall@10 | p50 ms | p95 ms |",
        "|---|" + "---:|" * (len(K_VALUES) + 6),
    ]
    for s in report.retrieval:
        hits = " | ".join(_pct(s.hit_at[k]) for k in K_VALUES)
        lines.append(
            f"| `{s.mode}` | {hits} | {s.mrr:.3f} | {_pct(s.precision_at_5)} | "
            f"{_pct(s.doc_hit_at_5)} | {_pct(s.doc_recall_at_10)} | "
            f"{s.latency_p50_ms:.0f} | {s.latency_p95_ms:.0f} |"
        )

    misses = _misses(report)
    if misses:
        lines += ["", "Questions with no relevant passage in the top 5:", ""]
        lines += [f"- `{mode}`: {', '.join(ids)}" for mode, ids in misses.items()]

    if report.gate:
        lines += [
            "",
            "## Relevance gate (cross-encoder score threshold)",
            "",
            "If the best reranked passage scores below the threshold, the question is refused "
            "without calling the LLM.",
            "",
            "| Threshold | In-scope refused (bad) | Relevant passages dropped (bad) | "
            "Out-of-scope refused early (good) |",
            "|---:|---:|---:|---:|",
        ]
        for row in report.gate:
            lines.append(
                f"| {row.threshold:g} | {_pct(row.in_scope_gated)} | "
                f"{_pct(row.relevant_dropped)} | {_pct(row.out_of_scope_gated)} |"
            )
        rec = report.recommended_gate
        lines += [
            "",
            f"Recommended `MIN_RERANK_SCORE`: **{rec:g}**: the lowest threshold with the best "
            "early refusal rate that loses no in-scope question or relevant passage on this set "
            "(lowest, to keep a safety margin for unseen questions)."
            if rec is not None
            else "No threshold separates in-scope from out-of-scope questions cleanly on this set.",
        ]

    g = report.generation
    if g:
        lines += [
            "",
            f"## Answer generation (`{g.mode}`, `{g.model}`)",
            "",
            "| Metric | Value |",
            "|---|---:|",
            f"| Answerable questions answered | {_pct(g.answer_rate)} ({g.in_scope}) |",
            f"| Out-of-scope questions refused | {_pct(g.correct_refusal_rate)} "
            f"({g.out_of_scope}) |",
            f"| Expected facts present in answer | {_pct(g.fact_recall)} |",
            f"| Citations pointing to a gold document | {_pct(g.citation_doc_precision)} |",
            f"| Citations to a passage containing gold evidence | {_pct(g.citation_support)} |",
            f"| End-to-end latency p50 / p95 | {g.latency_p50_ms / 1000:.1f}s / "
            f"{g.latency_p95_ms / 1000:.1f}s |",
            f"| Provider errors | {g.errors} |",
            "",
            "Fact recall is a string check on key numbers and terms, so it is a lower bound "
            "(a correct paraphrase can miss it). The last citation row is strict: a cited passage "
            "can support the answer without containing the exact gold evidence string.",
        ]
        weak = [(r, _issues(r)) for r in report.generation_rows]
        weak = [(r, issues) for r, issues in weak if issues]
        if weak:
            lines += ["", "### Cases to review", ""]
            lines += [f"- `{r.question_id}`: {'; '.join(issues)}" for r, issues in weak]
    lines.append("")
    return "\n".join(lines)


def _issues(r: GenerationRow) -> list[str]:
    if r.out_of_scope:
        return ["answered an out-of-scope question"] if r.status == "answered" else []
    if r.status != "answered":
        return [f"{r.status} ({r.reason})" if r.reason else r.status]
    issues = []
    if r.fact_recall is not None and r.fact_recall < 1:
        issues.append(f"fact recall {_pct(r.fact_recall)}")
    if r.citation_support == 0:
        issues.append("no cited passage contains the gold evidence (check faithfulness)")
    return issues


def _misses(report: EvaluationReport) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for row in report.retrieval_rows:
        if not row.out_of_scope and not any(row.relevance[:5]):
            out.setdefault(row.mode, []).append(row.question_id)
    return out
