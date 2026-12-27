"""Verifiable citation builder derived strictly from retrieved chunk metadata."""

from __future__ import annotations

import re
from typing import Iterable, List, Set

from pydantic import BaseModel

from src.chunking import DocumentChunk


class Citation(BaseModel):
    """Structured citation anchored strictly to real PDF metadata."""

    source_id: int
    source: str
    document_title: str
    section: str
    page: int
    page_end: int
    chunk_id: str
    score: float

    def format_line(self) -> str:
        """Human-readable citation line matching the assignment specification."""
        page_label = (
            f"Page {self.page}"
            if self.page == self.page_end
            else f"Pages {self.page}–{self.page_end}"
        )
        # Clean redundant "Section 23 FAQ — Q001: ..." prefix length nicely.
        section_clean = re.sub(r"\s+", " ", self.section).strip()
        if len(section_clean) > 110:
            section_clean = section_clean[:107].rstrip() + "..."
        return f"{self.document_title} — {section_clean} — {page_label} (`{self.source}`)"


# Matches both standalone [S1] and grouped [S1, S2, S3] citation brackets.
_BRACKET_GROUP_RE = re.compile(r"\[((?:S\d+)(?:\s*,\s*S\d+)*)\]")
_SINGLE_SID_RE = re.compile(r"S(\d+)")


def build_citations(
    retrieved_items: Iterable[tuple[DocumentChunk, float]],
) -> List[Citation]:
    """Create Citation objects ordered [S1], [S2], ... from actual retrieved chunks."""
    citations: List[Citation] = []
    for idx, (chunk, score) in enumerate(retrieved_items, start=1):
        citations.append(
            Citation(
                source_id=idx,
                source=chunk.source,
                document_title=chunk.document_title,
                section=chunk.section,
                page=chunk.page,
                page_end=chunk.page_end,
                chunk_id=chunk.chunk_id,
                score=round(float(score), 4),
            )
        )
    return citations


def extract_referenced_source_ids(answer_text: str) -> Set[int]:
    """Extract [S1] and grouped [S1, S2, S3] markers emitted by the LLM."""
    ids: Set[int] = set()
    for group in _BRACKET_GROUP_RE.findall(answer_text or ""):
        for num in _SINGLE_SID_RE.findall(group):
            ids.add(int(num))
    return ids


def validate_citations(
    answer_text: str,
    available_citations: List[Citation],
) -> tuple[List[Citation], List[int]]:
    """Keep only citations that actually exist in available_citations.

    Returns:
        (used_or_all_valid_citations, invalid_marker_ids)
    """
    if not available_citations:
        return [], sorted(extract_referenced_source_ids(answer_text))

    valid_map = {c.source_id: c for c in available_citations}
    referenced = extract_referenced_source_ids(answer_text)
    invalid = sorted(sid for sid in referenced if sid not in valid_map)
    matched = [valid_map[sid] for sid in sorted(referenced) if sid in valid_map]

    # If the model omitted inline [S#] markers but gave a grounded answer using
    # retrieved context, fall back to the actual retrieved sources (never invented).
    return (matched if matched else list(available_citations)), invalid


def strip_invalid_markers(answer_text: str, invalid_ids: List[int]) -> str:
    """Remove any hallucinated [S#] citation markers (standalone or grouped)."""
    if not invalid_ids:
        return answer_text.strip()
    invalid_set = {str(i) for i in invalid_ids}

    def _clean_group(match: re.Match[str]) -> str:
        tokens = [t.strip() for t in match.group(1).split(",")]
        kept = [t for t in tokens if t[1:] not in invalid_set]
        if not kept:
            return ""
        return "[" + ", ".join(kept) + "]"

    cleaned = _BRACKET_GROUP_RE.sub(_clean_group, answer_text)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"\s+([.,;:!?])", r"\1", cleaned)
    return cleaned.strip()
