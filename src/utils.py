"""Shared utility helpers for hashing, token estimation, logging, and redaction."""

from __future__ import annotations

import hashlib
import logging
import re
from pathlib import Path
from typing import Iterable, Sequence

_SECRET_PATTERNS: Sequence[re.Pattern[str]] = (
    re.compile(r"AIza[0-9A-Za-z\-_]{30,}"),
    re.compile(r"AQ\.[0-9A-Za-z\-_]{20,}"),
    re.compile(r"sk-[0-9A-Za-z\-_]{20,}"),
    re.compile(r"gh[pousr]_[0-9A-Za-z]{20,}"),
)


def get_logger(name: str = "finbase") -> logging.Logger:
    """Return a configured logger without leaking secrets."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter("[%(asctime)s] %(levelname)s %(name)s: %(message)s")
        )
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger


def redact_secrets(text: str) -> str:
    """Mask API keys or token-like strings before logging or displaying errors."""
    if not text:
        return ""
    masked = text
    for pattern in _SECRET_PATTERNS:
        masked = pattern.sub("[REDACTED_SECRET]", masked)
    return masked


def estimate_tokens(text: str) -> int:
    """Estimate token count conservatively (~4 characters per token for English)."""
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def sha256_text(text: str) -> str:
    """Compute a stable SHA-256 hex digest for a UTF-8 string."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    """Compute SHA-256 digest of a file's raw bytes."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def compute_corpus_fingerprint(
    pdf_paths: Iterable[Path],
    embedding_model: str,
    embedding_dimension: int,
    chunk_target_tokens: int,
    chunk_overlap_tokens: int,
    deduplicate_boilerplate: bool,
) -> str:
    """Build a deterministic fingerprint covering source PDFs and indexing config."""
    entries = []
    for p in sorted(pdf_paths, key=lambda x: x.name):
        entries.append(f"{p.name}:{sha256_file(p)}")
    entries.extend(
        [
            f"embed_model={embedding_model}",
            f"embed_dim={embedding_dimension}",
            f"chunk_target={chunk_target_tokens}",
            f"chunk_overlap={chunk_overlap_tokens}",
            f"dedup={deduplicate_boilerplate}",
            "schema=v2",
        ]
    )
    return sha256_text("|".join(entries))
