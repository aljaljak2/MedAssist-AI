"""Pure metric functions (no I/O), so they are unit-tested independently of models and data."""

import math
import statistics

from app.evaluation.dataset import normalize


def hit_at_k(relevance: list[bool], k: int) -> float:
    """1.0 if any of the first k results is relevant."""
    return float(any(relevance[:k]))


def reciprocal_rank(relevance: list[bool]) -> float:
    for rank, relevant in enumerate(relevance, start=1):
        if relevant:
            return 1.0 / rank
    return 0.0


def precision_at_k(relevance: list[bool], k: int) -> float:
    return sum(relevance[:k]) / k if k else 0.0


def doc_recall_at_k(retrieved_files: list[str], gold_files: set[str], k: int) -> float:
    """Share of gold documents represented in the first k results (matters for multi-doc Qs)."""
    if not gold_files:
        return 0.0
    return len(gold_files & set(retrieved_files[:k])) / len(gold_files)


def _compact(text: str) -> str:
    """Whitespace-free form: LLMs often write '14 %' with a narrow no-break space for '14%'."""
    return normalize(text).replace(" ", "")


def fact_recall(answer: str, expected_facts: list[list[str]]) -> float:
    """Share of expected fact groups present in the answer (any alternative counts)."""
    if not expected_facts:
        return 1.0
    text = _compact(answer)
    found = sum(any(_compact(alt) in text for alt in group) for group in expected_facts)
    return found / len(expected_facts)


def mean(values: list[float]) -> float:
    return statistics.fmean(values) if values else 0.0


def percentile(values: list[float], pct: float) -> float:
    """Nearest-rank percentile; adequate for the small samples used here."""
    if not values:
        return 0.0
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, math.ceil(pct / 100 * len(ordered)) - 1))
    return ordered[index]
