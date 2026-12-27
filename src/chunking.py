"""Section-aware chunking with table preservation and boilerplate deduplication."""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

from pydantic import BaseModel, Field

from src.document_loader import DocumentPage
from src.preprocessing import normalize_for_dedup
from src.utils import estimate_tokens, get_logger, sha256_text

logger = get_logger("finbase.chunking")

# Section heading patterns observed across all six FinBase PDFs.
_MAIN_SECTION_RE = re.compile(
    r"^(Section\s+(?:\d+(?:\.\d+)?|[A-Z]{2,5}-EXT-\d{3})\s*[:\-]\s*.+)$"
)
_SUB_SECTION_RE = re.compile(r"^(\d+\.\d+\s+[A-Z][^\n]{3,90})$")
_FAQ_ITEM_RE = re.compile(r"^(Q\d{3}\s*:\s*.+)$")
_TOC_LINE_RE = re.compile(r"^[•\-\*]?\s*\[Section\s+\d+.*\]\(#section-\d+\)\s*$")
_TOC_HEADER_RE = re.compile(r"^Table of Contents$", re.IGNORECASE)


class DocumentChunk(BaseModel):
    """A retrieval unit carrying complete source provenance metadata."""

    chunk_id: str
    source: str
    document_title: str
    document_code: str = ""
    section: str
    page: int = Field(ge=1)
    page_end: int = Field(ge=1)
    text: str
    token_estimate: int = 0
    content_type: str = "policy"  # policy | table | faq | exclusion
    canonical_signature: str = ""
    is_duplicate: bool = False
    duplicate_of: Optional[str] = None
    duplicate_count: int = 0
    duplicate_refs: List[str] = Field(default_factory=list)

    def to_metadata(self) -> Dict[str, object]:
        """Return compact metadata dictionary attached to vector index records."""
        return {
            "chunk_id": self.chunk_id,
            "source": self.source,
            "document_title": self.document_title,
            "document_code": self.document_code,
            "section": self.section,
            "page": self.page,
            "page_end": self.page_end,
            "token_estimate": self.token_estimate,
            "content_type": self.content_type,
            "is_duplicate": self.is_duplicate,
            "duplicate_count": self.duplicate_count,
            "duplicate_refs": self.duplicate_refs,
        }


class _SectionUnit(BaseModel):
    """Intermediate contiguous logical section before token-window splitting."""

    source: str
    document_title: str
    document_code: str
    section: str
    page: int
    page_end: int
    content_type: str
    blocks: List[str] = Field(default_factory=list)


def _strip_toc_lines(text: str) -> str:
    """Remove Markdown-style Table of Contents link blocks that add retrieval noise."""
    cleaned_lines: List[str] = []
    in_toc = False
    for line in text.splitlines():
        s = line.strip()
        if _TOC_HEADER_RE.match(s):
            in_toc = True
            continue
        if in_toc:
            if _TOC_LINE_RE.match(s) or not s:
                continue
            # First non-TOC line ends the TOC block.
            in_toc = False
        if _TOC_LINE_RE.match(s):
            continue
        cleaned_lines.append(line)
    return "\n".join(cleaned_lines).strip()


def _detect_content_type(section_title: str, text: str) -> str:
    lower_title = section_title.lower()
    if "exclusion" in lower_title or "prohibited" in lower_title or "unsupported" in lower_title:
        return "exclusion"
    if re.match(r"^q\d{3}\s*:", lower_title) or "faq" in lower_title:
        return "faq"
    if "| --- |" in text:
        return "table"
    return "policy"


def _segment_document_pages(pages: List[DocumentPage]) -> List[_SectionUnit]:
    """Group paragraphs across pages of a single document by section heading."""
    units: List[_SectionUnit] = []
    current_unit: Optional[_SectionUnit] = None
    active_parent_section = "Overview"

    for doc_page in pages:
        page_text = _strip_toc_lines(doc_page.text)
        if not page_text:
            continue

        # Split into paragraphs separated by blank lines (keeps Markdown tables intact).
        paragraphs = [p.strip() for p in re.split(r"\n{2,}", page_text) if p.strip()]

        for para in paragraphs:
            lines = [ln.strip() for ln in para.splitlines() if ln.strip()]
            if not lines:
                continue

            # Walk lines within a paragraph to detect headings embedded without blank lines.
            buffer: List[str] = []

            def _flush_buffer(target_unit: Optional[_SectionUnit]) -> None:
                if buffer and target_unit is not None:
                    joined = "\n".join(buffer).strip()
                    if joined:
                        target_unit.blocks.append(joined)
                        target_unit.page_end = max(target_unit.page_end, doc_page.page)
                    buffer.clear()

            for ln in lines:
                main_m = _MAIN_SECTION_RE.match(ln)
                sub_m = _SUB_SECTION_RE.match(ln) if not main_m else None
                faq_m = _FAQ_ITEM_RE.match(ln) if not (main_m or sub_m) else None

                # Keep Markdown table rows untouched as content.
                is_table_row = ln.startswith("|") and ln.endswith("|")

                if not is_table_row and main_m:
                    _flush_buffer(current_unit)
                    if current_unit and current_unit.blocks:
                        units.append(current_unit)
                    heading = main_m.group(1).strip()
                    active_parent_section = heading
                    current_unit = _SectionUnit(
                        source=doc_page.source,
                        document_title=doc_page.document_title,
                        document_code=doc_page.document_code,
                        section=heading,
                        page=doc_page.page,
                        page_end=doc_page.page,
                        content_type=_detect_content_type(heading, ""),
                        blocks=[],
                    )
                elif not is_table_row and sub_m and not ln.endswith("."):
                    _flush_buffer(current_unit)
                    if current_unit and current_unit.blocks:
                        units.append(current_unit)
                    sub_heading = sub_m.group(1).strip()
                    # Prefix parent major section number if helpful for readability.
                    section_label = sub_heading
                    if active_parent_section.startswith("Section ") and ":" in active_parent_section:
                        parent_tag = active_parent_section.split(":")[0].strip()
                        if not sub_heading.startswith(parent_tag):
                            section_label = f"{parent_tag} — {sub_heading}"
                    current_unit = _SectionUnit(
                        source=doc_page.source,
                        document_title=doc_page.document_title,
                        document_code=doc_page.document_code,
                        section=section_label,
                        page=doc_page.page,
                        page_end=doc_page.page,
                        content_type=_detect_content_type(section_label, ""),
                        blocks=[],
                    )
                elif not is_table_row and faq_m:
                    _flush_buffer(current_unit)
                    if current_unit and current_unit.blocks:
                        units.append(current_unit)
                    faq_heading = faq_m.group(1).strip()
                    # Include Section 23 context cleanly in the label.
                    faq_label = f"Section 23 FAQ — {faq_heading}"
                    current_unit = _SectionUnit(
                        source=doc_page.source,
                        document_title=doc_page.document_title,
                        document_code=doc_page.document_code,
                        section=faq_label,
                        page=doc_page.page,
                        page_end=doc_page.page,
                        content_type="faq",
                        blocks=[],
                    )
                else:
                    if current_unit is None:
                        # Header/metadata block on page 1 before Section 1.
                        current_unit = _SectionUnit(
                            source=doc_page.source,
                            document_title=doc_page.document_title,
                            document_code=doc_page.document_code,
                            section="Document Metadata & Overview",
                            page=doc_page.page,
                            page_end=doc_page.page,
                            content_type="policy",
                            blocks=[],
                        )
                    buffer.append(ln)

            _flush_buffer(current_unit)

    if current_unit and current_unit.blocks:
        units.append(current_unit)

    # Filter out bare document title header fragments that carry no policy content.
    filtered: List[_SectionUnit] = []
    for u in units:
        body = "\n\n".join(u.blocks).strip()
        if u.section == "Document Metadata & Overview" and len(body) < 180:
            continue
        if len(body) < 25:
            continue
        u.content_type = _detect_content_type(u.section, body)
        filtered.append(u)
    return filtered


def _split_unit_into_chunks(
    unit: _SectionUnit,
    target_tokens: int,
    overlap_tokens: int,
) -> List[Tuple[str, int, int]]:
    """Split a logical section into token-bounded chunks preserving tables intact."""
    full_body = "\n\n".join(unit.blocks).strip()
    header_prefix = f"{unit.document_title} | {unit.section}\n"
    full_text = f"{header_prefix}{full_body}"

    if estimate_tokens(full_text) <= target_tokens:
        return [(full_text, unit.page, unit.page_end)]

    # Split along block boundaries (tables stay whole unless alone > target_tokens).
    chunks: List[Tuple[str, int, int]] = []
    current_blocks: List[str] = []
    current_tokens = estimate_tokens(header_prefix)

    for block in unit.blocks:
        block_tokens = estimate_tokens(block)
        if current_blocks and (current_tokens + block_tokens) > target_tokens:
            chunk_body = "\n\n".join(current_blocks).strip()
            chunks.append((f"{header_prefix}{chunk_body}", unit.page, unit.page_end))

            # Build overlap tail from the last block(s) within overlap_tokens.
            overlap_blocks: List[str] = []
            acc = 0
            for prev in reversed(current_blocks):
                pt = estimate_tokens(prev)
                if overlap_blocks and (acc + pt) > overlap_tokens:
                    break
                if pt > overlap_tokens and overlap_blocks:
                    break
                overlap_blocks.insert(0, prev)
                acc += pt
                if acc >= overlap_tokens:
                    break

            current_blocks = overlap_blocks
            current_tokens = estimate_tokens(header_prefix) + sum(
                estimate_tokens(b) for b in current_blocks
            )

        current_blocks.append(block)
        current_tokens += block_tokens

    if current_blocks:
        chunk_body = "\n\n".join(current_blocks).strip()
        chunks.append((f"{header_prefix}{chunk_body}", unit.page, unit.page_end))

    return chunks


def chunk_pages(
    pages: List[DocumentPage],
    target_tokens: int = 900,
    overlap_tokens: int = 120,
    deduplicate_boilerplate: bool = True,
) -> Tuple[List[DocumentChunk], List[DocumentChunk]]:
    """Build section-aware chunks across all documents.

    Returns:
        (canonical_chunks, all_chunks):
        - canonical_chunks: unique representative chunks (when deduplication is on),
          each annotated with duplicate_count / duplicate_refs for transparency.
        - all_chunks: every chunk emitted before deduplication.
    """
    # Group pages by document source preserving page order.
    pages_by_doc: Dict[str, List[DocumentPage]] = {}
    for p in pages:
        pages_by_doc.setdefault(p.source, []).append(p)
    for src in pages_by_doc:
        pages_by_doc[src].sort(key=lambda x: x.page)

    all_chunks: List[DocumentChunk] = []
    for src in sorted(pages_by_doc.keys()):
        units = _segment_document_pages(pages_by_doc[src])
        for u_idx, unit in enumerate(units, start=1):
            pieces = _split_unit_into_chunks(unit, target_tokens, overlap_tokens)
            for p_idx, (chunk_text, p_start, p_end) in enumerate(pieces, start=1):
                cid = sha256_text(f"{src}|{unit.section}|{p_start}|{u_idx}|{p_idx}")[:12]
                # Signature excludes doc title prefix noise for better boilerplate match.
                body_only = chunk_text.split("\n", 1)[1] if "\n" in chunk_text else chunk_text
                sig_input = f"{src}|{unit.content_type}|{normalize_for_dedup(unit.section)}|{normalize_for_dedup(body_only)}"
                # For table/policy standards repeating across Sections 4-20, normalize section out too.
                if unit.content_type in ("policy", "table") and re.search(
                    r"(?:standards?|protocol)\s+\d+", unit.section, re.IGNORECASE
                ):
                    sig_input = f"{src}|template|{normalize_for_dedup(body_only)}"
                sig = sha256_text(sig_input)[:16]

                all_chunks.append(
                    DocumentChunk(
                        chunk_id=f"{Path_stem(src)}_{cid}",
                        source=src,
                        document_title=unit.document_title,
                        document_code=unit.document_code,
                        section=unit.section,
                        page=p_start,
                        page_end=p_end,
                        text=chunk_text,
                        token_estimate=estimate_tokens(chunk_text),
                        content_type=unit.content_type,
                        canonical_signature=sig,
                    )
                )

    if not deduplicate_boilerplate:
        return list(all_chunks), all_chunks

    seen: Dict[str, DocumentChunk] = {}
    canonical: List[DocumentChunk] = []
    for ch in all_chunks:
        if ch.canonical_signature in seen:
            master = seen[ch.canonical_signature]
            ch.is_duplicate = True
            ch.duplicate_of = master.chunk_id
            master.duplicate_count += 1
            ref = f"{ch.section} (p.{ch.page})"
            if len(master.duplicate_refs) < 25:
                master.duplicate_refs.append(ref)
        else:
            seen[ch.canonical_signature] = ch
            canonical.append(ch)

    logger.info(
        "Chunking complete: %d total chunks -> %d unique canonical chunks "
        "(%d boilerplate/repeated chunks consolidated)",
        len(all_chunks),
        len(canonical),
        len(all_chunks) - len(canonical),
    )
    return canonical, all_chunks


def Path_stem(filename: str) -> str:
    """Return stem of a filename without importing Path repeatedly."""
    return filename.rsplit(".", 1)[0]
