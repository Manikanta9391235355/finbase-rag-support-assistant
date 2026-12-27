"""Tests for PyMuPDF document loading, preprocessing, and metadata preservation."""

from pathlib import Path

from src.config import DATA_DIR
from src.document_loader import load_all_pdfs, load_pdf
from src.preprocessing import clean_text, normalize_currency_glyphs


def test_currency_glyph_normalization_preserves_numbers():
    raw = "Minimum deposit of ■1,000 up to ■50,00,000; PyMuPDF glyph I1,00,000 and I1.5L."
    cleaned, count, residual = normalize_currency_glyphs(raw)
    assert count == 4
    assert residual == 0
    assert "₹1,000" in cleaned
    assert "₹50,00,000" in cleaned
    assert "₹1,00,000" in cleaned
    assert "₹1.5L" in cleaned


def test_clean_text_flags_source_truncation_without_altering_digits():
    raw = "Contactless Tap | ■5,00,0 | Free"
    cleaned, report = clean_text(raw)
    assert "₹5,00,0" in cleaned  # Digits preserved verbatim, never guessed!
    assert any("5,00,0" in note for note in report.anomalies)


def test_clean_text_strips_leaked_markdown_asterisks():
    raw = "Penalty of **1.00%** applies; email `support@finbase.com`."
    cleaned, report = clean_text(raw)
    assert "**" not in cleaned
    assert "`" not in cleaned
    assert "1.00%" in cleaned
    assert "support@finbase.com" in cleaned
    assert report.markdown_artifacts_cleaned == 2


def test_load_single_pdf_preserves_title_and_page_numbers():
    pdf_path = DATA_DIR / "sample_5.pdf"
    pages, info = load_pdf(pdf_path)
    assert len(pages) == 26
    assert info["source"] == "sample_5.pdf"
    assert "Personal Loans" in pages[0].document_title
    assert [p.page for p in pages] == list(range(1, 27))
    # Page 3 contains foreclosure rules.
    assert "Foreclosure" in pages[2].text


def test_load_all_six_pdfs():
    pages, summary = load_all_pdfs(Path(DATA_DIR))
    assert summary.files_loaded == 6
    assert summary.total_pages == 152  # 25+25+26+25+26+25
    assert summary.empty_or_low_quality_pages == 0
    assert summary.total_currency_glyphs_normalized > 100
    assert summary.total_tables > 0
    assert len({p.source for p in pages}) == 6
