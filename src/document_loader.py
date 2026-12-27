"""PyMuPDF document loader with table extraction, metadata, and quality checks."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pymupdf as fitz  # PyMuPDF
from pydantic import BaseModel, Field

from src.preprocessing import PreprocessingReport, clean_text
from src.utils import get_logger

logger = get_logger("finbase.loader")

# Patterns matching authentic document metadata inside FinBase PDFs.
_DOC_CODE_RE = re.compile(r"Document Code:\s*(.+)", re.IGNORECASE)
_EFFECTIVE_DATE_RE = re.compile(r"Effective Date:\s*(.+)", re.IGNORECASE)
_ISSUING_AUTH_RE = re.compile(r"Issuing Authority:\s*(.+)", re.IGNORECASE)


class ExtractedTable(BaseModel):
    """Structured table extracted from a PDF page via PyMuPDF."""

    page: int
    headers: List[str] = Field(default_factory=list)
    rows: List[List[str]] = Field(default_factory=list)
    markdown: str = ""


class DocumentPage(BaseModel):
    """Cleaned text and metadata for a single PDF page."""

    source: str
    document_title: str
    document_code: str = ""
    effective_date: str = ""
    issuing_authority: str = ""
    page: int = Field(ge=1)
    total_pages: int = Field(ge=1)
    text: str
    raw_char_count: int = 0
    tables: List[ExtractedTable] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)
    currency_glyphs_normalized: int = 0
    is_low_quality: bool = False


class IngestionSummary(BaseModel):
    """Aggregate summary of loading all PDFs from the knowledge base."""

    files_loaded: int = 0
    total_pages: int = 0
    empty_or_low_quality_pages: int = 0
    total_tables: int = 0
    total_currency_glyphs_normalized: int = 0
    anomalies: List[str] = Field(default_factory=list)
    documents: List[Dict[str, object]] = Field(default_factory=list)


def _format_table_markdown(rows: List[List[Optional[str]]]) -> Tuple[List[str], List[List[str]], str]:
    """Convert raw PyMuPDF table rows to clean Markdown preserving header-value mapping."""
    cleaned_rows: List[List[str]] = []
    for row in rows:
        if not row:
            continue
        cleaned = [
            re.sub(r"\s+", " ", (cell or "").replace("\n", " ")).strip()
            for cell in row
        ]
        if any(cleaned):
            cleaned_rows.append(cleaned)

    if not cleaned_rows:
        return [], [], ""

    col_count = max(len(r) for r in cleaned_rows)
    padded = [r + [""] * (col_count - len(r)) for r in cleaned_rows]
    headers = padded[0]
    data_rows = padded[1:]

    md_lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * col_count) + " |",
    ]
    for r in data_rows:
        md_lines.append("| " + " | ".join(r) + " |")
    return headers, data_rows, "\n".join(md_lines)


def _extract_document_header(first_page_text: str, fallback_stem: str) -> Dict[str, str]:
    """Derive authentic title, code, effective date, and authority from page 1."""
    lines = [ln.strip() for ln in first_page_text.splitlines() if ln.strip()]
    title_parts: List[str] = []
    for ln in lines[:4]:
        if any(
            ln.lower().startswith(prefix)
            for prefix in ("document code:", "effective date:", "issuing authority:", "classification:", "table of contents")
        ):
            break
        title_parts.append(ln)
    title = " ".join(title_parts).strip() or fallback_stem

    doc_code_m = _DOC_CODE_RE.search(first_page_text)
    eff_date_m = _EFFECTIVE_DATE_RE.search(first_page_text)
    issuing_m = _ISSUING_AUTH_RE.search(first_page_text)

    return {
        "document_title": re.sub(r"\s+", " ", title),
        "document_code": doc_code_m.group(1).strip() if doc_code_m else "",
        "effective_date": eff_date_m.group(1).strip() if eff_date_m else "",
        "issuing_authority": issuing_m.group(1).strip() if issuing_m else "",
    }


def _extract_page_text_with_tables(page: fitz.Page, page_num: int) -> Tuple[str, List[ExtractedTable], List[str]]:
    """Extract text and tables in reading order using PyMuPDF's table finder."""
    warnings: List[str] = []
    tables_out: List[ExtractedTable] = []

    # Fast-path: pure text pages (e.g., TOC and FAQ pages) have no table grid drawings.
    # Skipping find_tables() on pages without vector lines speeds up ingestion >20x.
    try:
        drawings = page.get_drawings()
    except Exception:
        drawings = []
    if len(drawings) < 4:
        return page.get_text("text") or "", tables_out, warnings

    try:
        finder = page.find_tables(strategy="lines_strict")
        detected = list(finder.tables) if finder and finder.tables else []
    except Exception:
        try:
            finder = page.find_tables(strategy="lines")
            detected = list(finder.tables) if finder and finder.tables else []
        except Exception as exc2:
            warnings.append(f"Table detection fallback triggered on page {page_num}: {exc2}")
            detected = []

    if not detected:
        return page.get_text("text") or "", tables_out, warnings

    # Collect bounding boxes for detected tables to avoid duplicating raw cell text.
    table_items: List[Tuple[float, str]] = []
    table_rects: List[fitz.Rect] = []
    for tbl in detected:
        rect = fitz.Rect(tbl.bbox)
        raw_rows = tbl.extract() or []
        headers, data_rows, md = _format_table_markdown(raw_rows)
        if md:
            table_rects.append(rect)
            table_items.append((rect.y0, md))
            tables_out.append(
                ExtractedTable(
                    page=page_num,
                    headers=headers,
                    rows=data_rows,
                    markdown=md,
                )
            )

    if not table_rects:
        return page.get_text("text") or "", tables_out, warnings

    # Extract non-table text blocks and interleave with Markdown tables by y-coordinate.
    content_items: List[Tuple[float, str]] = list(table_items)
    for block in page.get_text("blocks"):
        # block = (x0, y0, x1, y1, text, block_no, block_type)
        if len(block) < 7 or block[6] != 0:
            continue
        b_rect = fitz.Rect(block[:4])
        b_text = (block[4] or "").strip()
        if not b_text:
            continue
        # Skip text blocks mostly contained within a detected table bbox.
        inside_table = False
        b_area = max(b_rect.get_area(), 1.0)
        for t_rect in table_rects:
            inter = b_rect & t_rect
            if not inter.is_empty and (inter.get_area() / b_area) > 0.45:
                inside_table = True
                break
        if not inside_table:
            content_items.append((b_rect.y0, b_text))

    content_items.sort(key=lambda item: item[0])
    combined = "\n\n".join(text for _, text in content_items)
    return combined, tables_out, warnings


def load_pdf(pdf_path: Path) -> Tuple[List[DocumentPage], Dict[str, object]]:
    """Load a single PDF file using PyMuPDF and return cleaned page objects."""
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    pages: List[DocumentPage] = []
    doc_glyph_count = 0
    doc_tables_count = 0
    doc_low_quality = 0
    doc_anomalies: List[str] = []

    with fitz.open(str(pdf_path)) as doc:
        total_pages = len(doc)
        if total_pages == 0:
            raise ValueError(f"PDF has zero pages: {pdf_path.name}")

        first_raw = doc[0].get_text("text") or ""
        header = _extract_document_header(first_raw, pdf_path.stem)

        for idx in range(total_pages):
            page_num = idx + 1
            page = doc[idx]
            raw_text, tables, tbl_warnings = _extract_page_text_with_tables(
                page, page_num
            )
            cleaned, prep = clean_text(raw_text)
            assert isinstance(prep, PreprocessingReport)

            # Also clean currency glyphs inside structured table cells.
            cleaned_tables: List[ExtractedTable] = []
            for t in tables:
                md_clean, md_prep = clean_text(t.markdown)
                cleaned_headers = [clean_text(h)[0] for h in t.headers]
                cleaned_rows = [[clean_text(c)[0] for c in r] for r in t.rows]
                cleaned_tables.append(
                    ExtractedTable(
                        page=t.page,
                        headers=cleaned_headers,
                        rows=cleaned_rows,
                        markdown=md_clean,
                    )
                )
                # Avoid double-counting glyphs since md is already embedded in raw_text.
                _ = md_prep

            warnings = list(tbl_warnings)
            is_low_quality = len(cleaned.strip()) < 40
            if is_low_quality:
                warnings.append(
                    f"Low or empty extracted text on {pdf_path.name} page {page_num} "
                    f"({len(cleaned.strip())} chars)."
                )
                doc_low_quality += 1
            if prep.residual_missing_glyphs > 0:
                warnings.append(
                    f"{prep.residual_missing_glyphs} unresolved missing glyph(s) on "
                    f"{pdf_path.name} page {page_num}."
                )
            for anomaly in prep.anomalies:
                note = f"{pdf_path.name} p.{page_num}: {anomaly}"
                warnings.append(note)
                if note not in doc_anomalies:
                    doc_anomalies.append(note)

            doc_glyph_count += prep.currency_glyphs_normalized
            doc_tables_count += len(cleaned_tables)

            pages.append(
                DocumentPage(
                    source=pdf_path.name,
                    document_title=header["document_title"],
                    document_code=header["document_code"],
                    effective_date=header["effective_date"],
                    issuing_authority=header["issuing_authority"],
                    page=page_num,
                    total_pages=total_pages,
                    text=cleaned,
                    raw_char_count=len(raw_text),
                    tables=cleaned_tables,
                    warnings=warnings,
                    currency_glyphs_normalized=prep.currency_glyphs_normalized,
                    is_low_quality=is_low_quality,
                )
            )

    info: Dict[str, object] = {
        "source": pdf_path.name,
        "document_title": header["document_title"],
        "document_code": header["document_code"],
        "effective_date": header["effective_date"],
        "pages": len(pages),
        "tables": doc_tables_count,
        "currency_glyphs_normalized": doc_glyph_count,
        "low_quality_pages": doc_low_quality,
        "anomalies": doc_anomalies,
    }
    logger.info(
        "Loaded %s (%s) — %d pages, %d tables, %d ₹ glyphs normalized, %d warnings",
        pdf_path.name,
        header["document_title"],
        len(pages),
        doc_tables_count,
        doc_glyph_count,
        len(doc_anomalies),
    )
    return pages, info


def load_all_pdfs(data_dir: Path) -> Tuple[List[DocumentPage], IngestionSummary]:
    """Load all PDF documents from data_dir sorted by filename."""
    pdf_paths = sorted(data_dir.glob("*.pdf"), key=lambda p: p.name)
    if not pdf_paths:
        raise FileNotFoundError(f"No PDF files found in {data_dir}")

    all_pages: List[DocumentPage] = []
    summary = IngestionSummary()

    for pdf_path in pdf_paths:
        pages, info = load_pdf(pdf_path)
        all_pages.extend(pages)
        summary.files_loaded += 1
        summary.total_pages += int(info["pages"])  # type: ignore[arg-type]
        summary.empty_or_low_quality_pages += int(info["low_quality_pages"])  # type: ignore[arg-type]
        summary.total_tables += int(info["tables"])  # type: ignore[arg-type]
        summary.total_currency_glyphs_normalized += int(
            info["currency_glyphs_normalized"]  # type: ignore[arg-type]
        )
        summary.anomalies.extend(list(info["anomalies"]))  # type: ignore[arg-type]
        summary.documents.append(info)

    return all_pages, summary
