"""Gold evaluation questions and the relevance rule used to score retrieval.

Relevance is defined by *evidence strings* rather than chunk ids: a passage is relevant when it
comes from a gold document and contains one of that document's evidence strings. This keeps the
gold set valid when chunk size or overlap changes, which is exactly what one wants to tune.
"""

import json
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

from app.retrieval.models import ChunkRecord

_DASHES = re.compile("[\u2010-\u2015\u2212\ufe63\uff0d]")
_SPACE = re.compile(r"\s+")


def normalize(text: str) -> str:
    """Case-, ligature-, dash- and whitespace-insensitive form for substring matching."""
    text = unicodedata.normalize("NFKC", text)
    text = _DASHES.sub("-", text)
    return _SPACE.sub(" ", text).strip().lower()


@dataclass(frozen=True)
class RelevantDoc:
    filename: str
    evidence: list[str]

    def matches(self, chunk: ChunkRecord) -> bool:
        if chunk.filename != self.filename:
            return False
        text = normalize(chunk.text)
        return any(normalize(e) in text for e in self.evidence)


@dataclass(frozen=True)
class EvalQuestion:
    id: str
    question: str
    relevant: list[RelevantDoc] = field(default_factory=list)
    # Groups of alternatives; a group is satisfied if the answer contains any alternative.
    expected_facts: list[list[str]] = field(default_factory=list)
    out_of_scope: bool = False

    @property
    def gold_filenames(self) -> set[str]:
        return {r.filename for r in self.relevant}

    def is_relevant(self, chunk: ChunkRecord) -> bool:
        return any(r.matches(chunk) for r in self.relevant)


def load_questions(path: Path) -> list[EvalQuestion]:
    raw = json.loads(path.read_text())
    questions = [
        EvalQuestion(
            id=q["id"],
            question=q["question"],
            relevant=[RelevantDoc(r["filename"], r["evidence"]) for r in q.get("relevant", [])],
            expected_facts=q.get("expected_facts", []),
            out_of_scope=q.get("out_of_scope", False),
        )
        for q in raw["questions"]
    ]
    ids = [q.id for q in questions]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate question ids in evaluation set")
    for q in questions:
        if not q.out_of_scope and not q.relevant:
            raise ValueError(f"In-scope question {q.id} has no relevant documents")
    return questions


def validate_gold(questions: list[EvalQuestion], chunks: list[ChunkRecord]) -> list[str]:
    """Problems with the gold set against the current index (empty list means valid).

    Every evidence string must occur in at least one indexed chunk of its document; otherwise
    the question could never be scored as a hit and would silently drag metrics down.
    """
    by_file: dict[str, list[ChunkRecord]] = {}
    for c in chunks:
        by_file.setdefault(c.filename, []).append(c)
    problems: list[str] = []
    for q in questions:
        for r in q.relevant:
            doc_chunks = by_file.get(r.filename)
            if not doc_chunks:
                problems.append(f"{q.id}: document {r.filename} is not indexed")
                continue
            for e in r.evidence:
                if not any(normalize(e) in normalize(c.text) for c in doc_chunks):
                    problems.append(f"{q.id}: evidence {e!r} not found in {r.filename}")
    return problems
