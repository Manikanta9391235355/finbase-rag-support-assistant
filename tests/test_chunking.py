"""Tests for section-aware chunking, table preservation, and boilerplate deduplication."""

from src.chunking import chunk_pages
from src.config import DATA_DIR
from src.document_loader import load_all_pdfs, load_pdf


def test_section_aware_chunking_preserves_foreclosure_section_and_metadata():
    pages, _ = load_pdf(DATA_DIR / "sample_5.pdf")
    canonical, all_chunks = chunk_pages(pages, target_tokens=900, overlap_tokens=120)
    assert len(all_chunks) > len(canonical)  # Boilerplate deduplication happened.

    foreclosure_chunks = [
        c for c in canonical if "Foreclosure Charges" in c.section or "Section 6.2" in c.section
    ]
    assert len(foreclosure_chunks) >= 1
    fc = foreclosure_chunks[0]
    assert fc.source == "sample_5.pdf"
    assert "Personal Loans" in fc.document_title
    assert fc.page == 3
    assert "3%" in fc.text
    assert "1.5%" in fc.text
    assert "6 months" in fc.text


def test_tables_preserved_with_headings():
    pages, _ = load_pdf(DATA_DIR / "sample_1.pdf")
    canonical, _ = chunk_pages(pages, target_tokens=900, overlap_tokens=120)
    fd_chunks = [c for c in canonical if "Section 1" in c.section and "7.50%" in c.text]
    assert len(fd_chunks) >= 1
    assert "Tenure Bucket" in fd_chunks[0].text or "8.00%" in fd_chunks[0].text
    assert "| --- |" in fd_chunks[0].text


def test_all_six_documents_chunked_with_unique_ids():
    pages, _ = load_all_pdfs(DATA_DIR)
    canonical, _ = chunk_pages(pages, target_tokens=900, overlap_tokens=120)
    sources = {c.source for c in canonical}
    assert sources == {
        "sample_1.pdf",
        "sample_2.pdf",
        "sample_3.pdf",
        "sample_4.pdf",
        "sample_5.pdf",
        "sample_6.pdf",
    }
    ids = [c.chunk_id for c in canonical]
    assert len(ids) == len(set(ids))
    # Table of contents links should not pollute chunks.
    assert not any("#section-1" in c.text for c in canonical)
