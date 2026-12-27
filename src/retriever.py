"""Semantic similarity retriever with thresholding, metadata boost, and diversity."""

from __future__ import annotations

from typing import List, Optional, Tuple

from pydantic import BaseModel

from src.chunking import DocumentChunk
from src.vector_store import EmbeddingProvider, FAISSVectorStore


class RetrievalResult(BaseModel):
    """Structured output returned by the retriever layer (UI-independent)."""

    query: str
    items: List[Tuple[DocumentChunk, float]]
    raw_top_score: float = 0.0
    threshold_applied: float = 0.0
    is_low_confidence: bool = False


class FinBaseRetriever:
    """Retrieves grounded, deduplicated policy chunks using FAISS cosine search."""

    def __init__(
        self,
        vector_store: FAISSVectorStore,
        embedder: EmbeddingProvider,
        top_k: int = 5,
        similarity_threshold: float = 0.35,
        source_hint_boost: float = 0.035,
        policy_section_boost: float = 0.02,
        fetch_multiplier: int = 4,
    ) -> None:
        self.vector_store = vector_store
        self.embedder = embedder
        self.top_k = top_k
        self.similarity_threshold = similarity_threshold
        self.source_hint_boost = source_hint_boost
        self.policy_section_boost = policy_section_boost
        self.fetch_multiplier = fetch_multiplier

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        similarity_threshold: Optional[float] = None,
        source_hints: Optional[List[str]] = None,
        source_filter: Optional[str] = None,
    ) -> RetrievalResult:
        """Retrieve top-k relevant chunks strictly above the confidence threshold."""
        k = top_k if top_k is not None else self.top_k
        threshold = (
            similarity_threshold
            if similarity_threshold is not None
            else self.similarity_threshold
        )

        if not query or not query.strip() or self.vector_store.size == 0:
            return RetrievalResult(
                query=query or "",
                items=[],
                raw_top_score=0.0,
                threshold_applied=threshold,
                is_low_confidence=True,
            )

        q_vec = self.embedder.embed_query(query.strip())
        candidate_k = min(self.vector_store.size, max(k * self.fetch_multiplier, 15))
        candidates = self.vector_store.search(q_vec, top_k=candidate_k)

        if not candidates:
            return RetrievalResult(
                query=query,
                items=[],
                raw_top_score=0.0,
                threshold_applied=threshold,
                is_low_confidence=True,
            )

        # Keep raw semantic top score before soft boosts so threshold stays honest.
        raw_top_score = max(score for _, score in candidates)

        # Optional hard source filter.
        if source_filter:
            candidates = [(c, s) for c, s in candidates if c.source == source_filter]

        # Threshold filter uses true semantic cosine similarity.
        above = [(c, s) for c, s in candidates if s >= threshold]
        if not above:
            return RetrievalResult(
                query=query,
                items=[],
                raw_top_score=round(raw_top_score, 4),
                threshold_applied=threshold,
                is_low_confidence=True,
            )

        # Apply gentle metadata-aware ranking boosts:
        # 1. Prefer documents matching explicit product hints.
        # 2. Prefer primary policy/table/exclusion sections over duplicate FAQ echoes.
        hint_set = set(source_hints or [])
        reranked: List[Tuple[DocumentChunk, float, float]] = []
        for chunk, raw_score in above:
            adjusted = raw_score
            if chunk.source in hint_set:
                adjusted += self.source_hint_boost
            if chunk.content_type in ("policy", "table", "exclusion"):
                adjusted += self.policy_section_boost
            reranked.append((chunk, raw_score, adjusted))

        reranked.sort(key=lambda x: x[2], reverse=True)

        # Ensure diversity: avoid duplicate canonical signatures in the top-k window.
        selected: List[Tuple[DocumentChunk, float]] = []
        seen_sigs = set()
        for chunk, raw_score, _ in reranked:
            sig = chunk.canonical_signature or chunk.chunk_id
            if sig in seen_sigs:
                continue
            seen_sigs.add(sig)
            selected.append((chunk, round(raw_score, 4)))
            if len(selected) >= k:
                break

        return RetrievalResult(
            query=query,
            items=selected,
            raw_top_score=round(raw_top_score, 4),
            threshold_applied=threshold,
            is_low_confidence=False,
        )
