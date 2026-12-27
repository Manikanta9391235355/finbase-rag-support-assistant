"""Tests for verifiable citation building and hallucinated-marker stripping."""

from src.chunking import DocumentChunk
from src.citations import (
    build_citations,
    extract_referenced_source_ids,
    strip_invalid_markers,
    validate_citations,
)


def _chunk(cid: str, source: str, page: int, section: str) -> DocumentChunk:
    return DocumentChunk(
        chunk_id=cid,
        source=source,
        document_title=f"Doc {source}",
        section=section,
        page=page,
        page_end=page,
        text="Sample text",
    )


def test_build_and_format_citations():
    items = [
        (_chunk("a", "sample_5.pdf", 3, "Section 6.2: Foreclosure Charges & Rules"), 0.91),
        (_chunk("b", "sample_2.pdf", 2, "Section 2: Auto-Reversal"), 0.72),
    ]
    citations = build_citations(items)
    assert len(citations) == 2
    line = citations[0].format_line()
    assert "sample_5.pdf" in line
    assert "Section 6.2" in line
    assert "Page 3" in line


def test_validate_citations_filters_invalid_markers():
    items = [(_chunk("a", "sample_5.pdf", 3, "Section 6.2"), 0.88)]
    available = build_citations(items)

    answer = "Foreclosure is 3% before 24 months [S1] and waived on Mars [S9]."
    assert extract_referenced_source_ids(answer) == {1, 9}

    valid, invalid = validate_citations(answer, available)
    assert len(valid) == 1
    assert valid[0].source_id == 1
    assert invalid == [9]

    cleaned = strip_invalid_markers(answer, invalid)
    assert "[S1]" in cleaned
    assert "[S9]" not in cleaned


def test_no_citations_when_no_retrieved_sources():
    valid, invalid = validate_citations("Made up claim [S1].", [])
    assert valid == []
    assert invalid == [1]


def test_grouped_citation_brackets_parsed_and_cleaned():
    items = [
        (_chunk("a", "sample_1.pdf", 2, "Section 4"), 0.85),
        (_chunk("b", "sample_1.pdf", 2, "Section 5"), 0.82),
    ]
    available = build_citations(items)
    answer = "Minimum SIP is ₹100 [S1, S2, S9]."
    assert extract_referenced_source_ids(answer) == {1, 2, 9}
    valid, invalid = validate_citations(answer, available)
    assert [c.source_id for c in valid] == [1, 2]
    assert invalid == [9]
    assert strip_invalid_markers(answer, invalid) == "Minimum SIP is ₹100 [S1, S2]."
