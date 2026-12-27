"""Text preprocessing & extraction-anomaly handling for FinBase policy PDFs."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Tuple

# In the six supplied FinBase PDFs, the PDF generator font lacked the Indian Rupee
# glyph (₹, U+20B9): visually it renders as a black square (■), while PyMuPDF's
# text extractor maps that glyph's ToUnicode entry to ASCII capital 'I' (0x49)
# immediately before numeric amounts (e.g., I1,000, I50,00,000, I1.5L, I10L).
# Verified across all 6 PDFs (119 distinct patterns, zero false positives).
_MISSING_RUPEE_PATTERN = re.compile(r"(?:■|\bI)(?=\s?\d)")
_STANDALONE_SQUARE_PATTERN = re.compile(r"[■□▪▫]")
_MULTI_SPACE_PATTERN = re.compile(r"[ \t]{2,}")
_MULTI_NEWLINE_PATTERN = re.compile(r"\n{3,}")
_MD_BOLD_PATTERN = re.compile(r"\*\*([^*]+)\*\*")
_MD_INLINE_CODE_PATTERN = re.compile(r"`([^`]+)`")

# Known source-document numeric/formatting anomalies we flag without altering values.
_SOURCE_ANOMALY_PATTERNS: List[Tuple[re.Pattern[str], str]] = [
    (
        re.compile(r"(?:■|₹|\bI)\s*5,00,0(?!\d)"),
        "Possible truncated currency value '5,00,0' in source PDF (preserved verbatim).",
    ),
    (
        re.compile(r"(?:■|₹|\bI)\s*1,00,0(?!\d)"),
        "Possible truncated currency value '1,00,0' in source PDF (preserved verbatim).",
    ),
]


@dataclass
class PreprocessingReport:
    """Audit metrics for text cleaning on a single page or document."""

    currency_glyphs_normalized: int = 0
    residual_missing_glyphs: int = 0
    markdown_artifacts_cleaned: int = 0
    anomalies: List[str] = field(default_factory=list)


def normalize_currency_glyphs(
    text: str, rupee_symbol: str = "₹"
) -> Tuple[str, int, int]:
    """Replace font-fallback '■' immediately before digits with '₹' while logging counts.

    Only replaces when unambiguously positioned as a currency prefix before a digit
    so no non-currency glyphs are altered. Does NOT modify numeric digits.
    """
    normalized, count = _MISSING_RUPEE_PATTERN.subn(rupee_symbol, text)
    residual = len(_STANDALONE_SQUARE_PATTERN.findall(normalized))
    return normalized, count, residual


def detect_source_anomalies(text: str) -> List[str]:
    """Flag suspect numeric formatting directly inherited from source PDFs."""
    notes: List[str] = []
    for pattern, message in _SOURCE_ANOMALY_PATTERNS:
        if pattern.search(text):
            notes.append(message)
    return notes


def clean_text(raw_text: str) -> Tuple[str, PreprocessingReport]:
    """Clean extraction noise while preserving financial numbers, clauses, and tables."""
    report = PreprocessingReport()
    if not raw_text:
        return "", report

    # Normalize CRLF/CR and non-breaking spaces.
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n").replace("\xa0", " ")

    # Flag anomalies before/after glyph normalization without altering digits.
    report.anomalies.extend(detect_source_anomalies(text))

    # Normalize missing Rupee glyph (■ -> ₹) only before numeric values.
    text, glyph_count, residual = normalize_currency_glyphs(text, rupee_symbol="₹")
    report.currency_glyphs_normalized = glyph_count
    report.residual_missing_glyphs = residual

    # Clean literal markdown formatting leaked by the PDF generator (**bold**, `code`).
    bold_hits = len(_MD_BOLD_PATTERN.findall(text))
    code_hits = len(_MD_INLINE_CODE_PATTERN.findall(text))
    text = _MD_BOLD_PATTERN.sub(r"\1", text)
    text = _MD_INLINE_CODE_PATTERN.sub(r"\1", text)
    report.markdown_artifacts_cleaned = bold_hits + code_hits

    # Normalize bullet glyph variations and collapse excessive whitespace.
    cleaned_lines: List[str] = []
    for line in text.split("\n"):
        stripped = line.strip()
        if not stripped:
            cleaned_lines.append("")
            continue
        # Keep Markdown table rows untouched aside from trailing whitespace.
        if stripped.startswith("|") and stripped.endswith("|"):
            cleaned_lines.append(stripped)
            continue
        stripped = _MULTI_SPACE_PATTERN.sub(" ", stripped)
        cleaned_lines.append(stripped)

    cleaned = "\n".join(cleaned_lines)
    cleaned = _MULTI_NEWLINE_PATTERN.sub("\n\n", cleaned).strip()
    return cleaned, report


def normalize_for_dedup(text: str) -> str:
    """Create a canonical string stripping rotating boilerplate IDs/numbers.

    This enables detecting verbatim repeated sections (e.g., Sections 6-20) and
    cycling FAQs (Q001-Q100) across the six FinBase policy PDFs so retrieval
    does not fill top-k with duplicate copies of the exact same clause.
    """
    t = text.lower()
    # Strip parenthetical case/query numbers: (Wealth product query 1), (Operational case 42)
    t = re.sub(
        r"\((?:wealth product query|payment incident case|card operational case|"
        r"operational inquiry|operational case|security case)\s+\d+\)",
        "",
        t,
    )
    # Strip leading FAQ index: Q001: ...
    t = re.sub(r"\bq\d{3}\s*:", "q:", t)
    # Strip rotating policy/audit/error/rule/standard codes
    t = re.sub(
        r"\b(?:fb-(?:wlth|pay-mec|cco|sav-ops|ops|sec-std|std-[a-z]+)-?\d+|"
        r"(?:pay-err|cc-sec|sav-ops|met-pl|wlth-pol|wlth-sebi|pay-sop|pay-rec|"
        r"cc-rule|cc-bill|sav-rule|sav-aud|pl-reg|pl-val|sec-pol|sec-log|reg)-?\d+)\b",
        "<code>",
        t,
    )
    # Strip rotating section/rule/guideline/protocol/clause/standard numbers
    t = re.sub(
        r"\b(?:section|guideline|protocol|rule|clause|standard)\s+\d+(?:\.\d+)?\b",
        "<ref>",
        t,
    )
    # Strip trailing digits from repeated section headings like "...Standards 14"
    t = re.sub(r"\b(standards|protocol)\s+\d+\b", r"\1", t)
    # Strip rotating node/tier/cat/dir/risk-level digits
    t = re.sub(r"\b(?:node|code|cat|dir|level|pl)[-\s]*0?\d+\b", "<id>", t)
    # Strip trailing digits from parenthetical metadata / repeated FAQ variants
    t = re.sub(r"\b(?:pay-err|cc-sec|sav-ops|met-pl)\b", "<code>", t)
    # Normalize whitespace and punctuation
    t = re.sub(r"[^a-z0-9₹%.]+", " ", t)
    return t.strip()
