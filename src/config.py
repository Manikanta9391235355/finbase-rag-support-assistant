"""Configuration management using Pydantic and environment/Streamlit secrets."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from pydantic import BaseModel, Field

# Project root resolved relative to this file (cloud-safe, no hardcoded paths).
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
INDEX_DIR: Path = PROJECT_ROOT / "vector_index"
EVAL_DIR: Path = PROJECT_ROOT / "evaluation"
EVAL_RESULTS_DIR: Path = EVAL_DIR / "evaluation_results"

# Load local .env if present (never overrides already-set env vars).
load_dotenv(PROJECT_ROOT / ".env", override=False)


def _get_secret(key: str, default: Optional[str] = None) -> Optional[str]:
    """Read a setting from environment variables, falling back to Streamlit secrets."""
    val = os.getenv(key)
    if val is not None and str(val).strip() != "":
        return str(val).strip()
    try:
        import streamlit as st

        if key in st.secrets:
            secret_val = st.secrets[key]
            if secret_val is not None and str(secret_val).strip() != "":
                return str(secret_val).strip()
    except Exception:
        # Outside a Streamlit runtime or secrets not configured.
        pass
    return default


class Settings(BaseModel):
    """Runtime settings for the FinBase RAG Customer Support Assistant."""

    gemini_api_key: str = Field(default="")
    gemini_model: str = Field(default="gemini-2.5-flash")
    gemini_embedding_model: str = Field(default="gemini-embedding-001")
    embedding_dimension: int = Field(default=768, ge=128, le=3072)

    chunk_target_tokens: int = Field(default=900, ge=150, le=2500)
    chunk_overlap_tokens: int = Field(default=120, ge=0, le=500)
    top_k: int = Field(default=5, ge=1, le=20)
    similarity_threshold: float = Field(default=0.35, ge=0.0, le=1.0)
    gemini_temperature: float = Field(default=0.1, ge=0.0, le=1.0)

    max_input_length: int = Field(default=1000, ge=100, le=4000)
    max_history_turns: int = Field(default=6, ge=0, le=20)

    data_dir: Path = Field(default=DATA_DIR)
    index_dir: Path = Field(default=INDEX_DIR)
    deduplicate_boilerplate: bool = Field(default=True)

    @property
    def has_api_key(self) -> bool:
        key = self.gemini_api_key.strip()
        return bool(key) and key != "your_gemini_api_key_here"

    @classmethod
    def from_env(cls) -> "Settings":
        """Load validated settings from environment variables and Streamlit secrets."""
        return cls(
            gemini_api_key=_get_secret("GEMINI_API_KEY", "") or "",
            gemini_model=_get_secret("GEMINI_MODEL", "gemini-2.5-flash")
            or "gemini-2.5-flash",
            gemini_embedding_model=_get_secret(
                "GEMINI_EMBEDDING_MODEL", "gemini-embedding-001"
            )
            or "gemini-embedding-001",
            embedding_dimension=int(_get_secret("EMBEDDING_DIMENSION", "768") or 768),
            chunk_target_tokens=int(_get_secret("CHUNK_TARGET_TOKENS", "900") or 900),
            chunk_overlap_tokens=int(_get_secret("CHUNK_OVERLAP_TOKENS", "120") or 120),
            top_k=int(_get_secret("TOP_K", "5") or 5),
            similarity_threshold=float(
                _get_secret("SIMILARITY_THRESHOLD", "0.35") or 0.35
            ),
            gemini_temperature=float(_get_secret("GEMINI_TEMPERATURE", "0.1") or 0.1),
            max_input_length=int(_get_secret("MAX_INPUT_LENGTH", "1000") or 1000),
            max_history_turns=int(_get_secret("MAX_HISTORY_TURNS", "6") or 6),
        )


def get_settings() -> Settings:
    """Return current runtime settings."""
    return Settings.from_env()
