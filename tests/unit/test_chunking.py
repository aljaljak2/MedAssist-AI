import pytest

from app.ingestion.chunking import chunk_pages, detect_section, split_sentences
from app.ingestion.pdf_parser import PageText


def sentences(n: int, prefix: str = "Sentence") -> str:
    return " ".join(f"{prefix} {i} describes blood pressure targets in adults." for i in range(n))


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ("Methods", "Methods"),
        ("2. Materials and Methods", "Methods"),
        ("CONCLUSIONS", "Conclusions"),
        ("Strengths and limitations:", "Limitations"),
        ("Pathogenesis of insulin resistance", None),
        ("Methods were applied to all patients in the cohort.", None),
    ],
)
def test_detect_section(line: str, expected: str | None) -> None:
    assert detect_section(line) == expected


def test_sentence_split_keeps_abbreviations() -> None:
    parts = split_sentences("Smith et al. reported HbA1c changes. Fig. 2 shows this. Done.")
    assert parts == ["Smith et al. reported HbA1c changes.", "Fig. 2 shows this.", "Done."]


def test_chunks_respect_size_and_have_overlap() -> None:
    chunks = chunk_pages([PageText(1, sentences(60))], chunk_size=100, overlap=20)
    assert len(chunks) > 3
    assert all(c.token_count <= 100 for c in chunks)
    # Trailing sentences of chunk N are repeated at the start of chunk N+1.
    first_sentence_of_next = chunks[1].text.split(". ")[0]
    assert first_sentence_of_next in chunks[0].text
    assert not chunks[1].text.startswith(chunks[0].text[:30])


def test_chunks_do_not_cross_sections_and_track_pages() -> None:
    pages = [
        PageText(1, f"Methods\n{sentences(5, 'Method')}"),
        PageText(2, f"Results\n{sentences(5, 'Result')}"),
        PageText(3, f"Conclusions\n{sentences(3, 'Conclusion')}"),
    ]
    chunks = chunk_pages(pages, chunk_size=300, overlap=30)
    assert [c.section for c in chunks] == ["Methods", "Results", "Conclusions"]
    assert [(c.page_start, c.page_end) for c in chunks] == [(1, 1), (2, 2), (3, 3)]
    assert [c.index for c in chunks] == [0, 1, 2]


def test_long_sentence_is_split() -> None:
    table_like = " ".join(["value"] * 400)
    chunks = chunk_pages([PageText(1, table_like)], chunk_size=100, overlap=10)
    assert len(chunks) >= 4


def test_unstructured_review_is_not_labelled_introduction() -> None:
    pages = [PageText(1, f"Introduction\n{sentences(4)}\nPathogenesis\n{sentences(4)}")]
    assert {c.section for c in chunk_pages(pages)} == {"Body"}


def test_invalid_overlap() -> None:
    with pytest.raises(ValueError):
        chunk_pages([PageText(1, "x")], chunk_size=50, overlap=50)
