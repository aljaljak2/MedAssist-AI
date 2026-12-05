"""Citation resolution: turn the model's [n] markers into verified references.

- Markers pointing at passages that were not provided are removed (never shown to users).
- Remaining markers are renumbered 1..m in order of first appearance, so the answer reads
  [1], [2], ... and the citation list contains only sources actually used.
"""

import re
from dataclasses import dataclass

from app.retrieval.models import RetrievedChunk

# Matches [3], [3, 4], [3,4,5] and [3-5].
_MARKER = re.compile(r"\[(\d+(?:\s*[-,]\s*\d+)*)\]")
# gpt-oss models are trained on a browsing format and often cite with lenticular brackets,
# e.g. 【1†L9-L12】 or 【1】, despite instructions; rewrite those to [1] before resolution.
_FULLWIDTH_MARKER = re.compile(
    "\u3010\\s*(\\d+(?:\\s*[-,]\\s*\\d+)*)\\s*(?:\u2020[^\u3011]*)?\u3011"
)
_SPACE_BEFORE_PUNCT = re.compile(r"\s+([.,;:])")


@dataclass(frozen=True)
class Citation:
    number: int  # number as shown in the final answer
    source_index: int  # 1-based position in the retrieved passages given to the model
    hit: RetrievedChunk


@dataclass(frozen=True)
class ResolvedAnswer:
    text: str
    citations: list[Citation]
    invalid_markers: int  # markers that referenced passages that do not exist


def _expand(group: str) -> list[int]:
    numbers: list[int] = []
    for part in group.split(","):
        part = part.strip()
        if "-" in part:
            lo, hi = (int(x) for x in part.split("-", 1))
            if lo <= hi and hi - lo < 20:
                numbers.extend(range(lo, hi + 1))
        else:
            numbers.append(int(part))
    return numbers


def resolve_citations(text: str, sources: list[RetrievedChunk]) -> ResolvedAnswer:
    renumber: dict[int, int] = {}  # source index -> display number
    invalid = 0

    def replace(match: re.Match[str]) -> str:
        nonlocal invalid
        shown: list[int] = []
        for n in _expand(match.group(1)):
            if not 1 <= n <= len(sources):
                invalid += 1
                continue
            display = renumber.setdefault(n, len(renumber) + 1)
            if display not in shown:
                shown.append(display)
        return "".join(f"[{d}]" for d in shown)

    text = _FULLWIDTH_MARKER.sub(r"[\1]", text)
    rewritten = _MARKER.sub(replace, text)
    rewritten = _SPACE_BEFORE_PUNCT.sub(r"\1", rewritten).strip()
    citations = [
        Citation(number=display, source_index=n, hit=sources[n - 1])
        for n, display in sorted(renumber.items(), key=lambda kv: kv[1])
    ]
    return ResolvedAnswer(text=rewritten, citations=citations, invalid_markers=invalid)
