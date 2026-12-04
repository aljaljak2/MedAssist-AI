from app.ingestion.normalize import clean_text, normalize_pages, remove_repeated_lines
from app.ingestion.pdf_parser import PageText


def test_joins_hyphenated_line_breaks() -> None:
    assert clean_text("antihyperten-\nsive therapy") == "antihypertensive therapy"


def test_removes_running_headers_even_with_changing_page_numbers() -> None:
    pages = [
        PageText(i, f"Hypertension. 2022;79:{290 + i} DOI: 10.1161/X\n{body}")
        for i, body in enumerate(["Alpha", "Beta", "Gamma", "Delta", "Epsilon"], start=1)
    ]
    cleaned = remove_repeated_lines(pages)
    assert all("DOI" not in p.text for p in cleaned)
    assert cleaned[2].text == "Gamma"


def test_strips_reference_list_in_second_half() -> None:
    pages = [PageText(i, f"Content page {i}") for i in range(1, 5)]
    pages.append(PageText(5, "Final conclusions.\nReferences\n1. Smith J. Diabetes. 2020."))
    result = normalize_pages(pages)
    assert result[-1].text == "Final conclusions."
    assert all("Smith" not in p.text for p in result)


def test_keeps_references_mention_in_first_half() -> None:
    pages = [PageText(1, "Contents\nReferences")] + [PageText(i, f"p{i}") for i in range(2, 6)]
    assert normalize_pages(pages)[0].text == "Contents\nReferences"
