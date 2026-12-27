"""Google Gemini embedding client built on the official google-genai SDK."""

from __future__ import annotations

import re
import time
from typing import List, Optional, Sequence

import numpy as np
from google import genai
from google.genai import types

from src.utils import get_logger, redact_secrets

logger = get_logger("finbase.embeddings")


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """L2-normalize embedding vectors for cosine similarity via inner product."""
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return (vectors / norms).astype(np.float32)


_RETRY_DELAY_RE = re.compile(r"retry\s+(?:in\s+)?(\d+(?:\.\d+)?)s|retryDelay['\"]?\s*:\s*['\"]?(\d+(?:\.\d+)?)s", re.I)


def _extract_retry_delay_seconds(error_msg: str, default_wait: float) -> float:
    """Parse Google API retryDelay hints from 429 RESOURCE_EXHAUSTED responses."""
    m = _RETRY_DELAY_RE.search(error_msg or "")
    if not m:
        return default_wait
    raw = m.group(1) or m.group(2)
    try:
        return min(max(float(raw) + 2.0, default_wait), 75.0)
    except (TypeError, ValueError):
        return default_wait


class GeminiEmbeddingClient:
    """Batch embedding wrapper using google-genai with retry and normalization."""

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-embedding-001",
        output_dimensionality: Optional[int] = 768,
        batch_size: int = 32,
        max_retries: int = 5,
    ) -> None:
        if not api_key or api_key == "your_gemini_api_key_here":
            raise ValueError("A valid GEMINI_API_KEY is required for embeddings.")
        self.model = model
        self.output_dimensionality = output_dimensionality
        self.batch_size = max(1, min(batch_size, 100))
        self.max_retries = max_retries
        self._client = genai.Client(api_key=api_key)

    def _embed_batch(self, texts: Sequence[str], task_type: str) -> List[List[float]]:
        cfg_kwargs = {"task_type": task_type}
        if self.output_dimensionality:
            cfg_kwargs["output_dimensionality"] = self.output_dimensionality
        config = types.EmbedContentConfig(**cfg_kwargs)

        last_err: Optional[Exception] = None
        for attempt in range(1, self.max_retries + 1):
            try:
                response = self._client.models.embed_content(
                    model=self.model,
                    contents=list(texts),
                    config=config,
                )
                return [list(emb.values) for emb in response.embeddings]
            except Exception as exc:
                last_err = exc
                safe_msg = redact_secrets(str(exc))
                default_wait = min(2 ** attempt, 20)
                wait_s = _extract_retry_delay_seconds(safe_msg, default_wait)
                logger.warning(
                    "Embedding batch failed (attempt %d/%d): %s — retrying in %.1fs",
                    attempt,
                    self.max_retries,
                    safe_msg[:260],
                    wait_s,
                )
                if attempt < self.max_retries:
                    time.sleep(wait_s)
        raise RuntimeError(
            f"Failed to generate embeddings after {self.max_retries} attempts: "
            f"{redact_secrets(str(last_err))}"
        )

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        """Embed document chunks with RETRIEVAL_DOCUMENT task type."""
        if not texts:
            dim = self.output_dimensionality or 768
            return np.zeros((0, dim), dtype=np.float32)

        all_vectors: List[List[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            all_vectors.extend(
                self._embed_batch(batch, task_type="RETRIEVAL_DOCUMENT")
            )
            logger.info(
                "Embedded %d / %d chunks (%s)",
                min(start + self.batch_size, len(texts)),
                len(texts),
                self.model,
            )

        arr = np.asarray(all_vectors, dtype=np.float32)
        return l2_normalize(arr)

    def embed_query(self, query: str) -> np.ndarray:
        """Embed a single user query with RETRIEVAL_QUERY task type."""
        vectors = self._embed_batch([query], task_type="RETRIEVAL_QUERY")
        arr = np.asarray(vectors, dtype=np.float32)
        return l2_normalize(arr)
