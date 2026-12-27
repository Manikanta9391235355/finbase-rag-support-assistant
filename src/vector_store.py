"""FAISS vector store with metadata persistence and fingerprint-based invalidation."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Protocol, Tuple

import faiss
import numpy as np

from src.chunking import DocumentChunk
from src.utils import get_logger

logger = get_logger("finbase.vector_store")

INDEX_FILENAME = "finbase.faiss"
CHUNKS_FILENAME = "chunks_metadata.json"
MANIFEST_FILENAME = "manifest.json"


class EmbeddingProvider(Protocol):
    """Protocol satisfied by GeminiEmbeddingClient and test fakes."""

    model: str

    def embed_documents(self, texts: List[str]) -> np.ndarray: ...

    def embed_query(self, query: str) -> np.ndarray: ...


class FAISSVectorStore:
    """Cosine-similarity FAISS index (IndexFlatIP on L2-normalized vectors)."""

    def __init__(
        self,
        index: Optional[faiss.Index] = None,
        chunks: Optional[List[DocumentChunk]] = None,
        manifest: Optional[Dict[str, object]] = None,
    ) -> None:
        self.index: Optional[faiss.Index] = index
        self.chunks: List[DocumentChunk] = chunks or []
        self.manifest: Dict[str, object] = manifest or {}

    @property
    def size(self) -> int:
        return int(self.index.ntotal) if self.index is not None else 0

    def build(
        self,
        chunks: List[DocumentChunk],
        embeddings: np.ndarray,
        corpus_fingerprint: str,
        embedding_model: str,
        embedding_dimension: int,
        total_chunks_before_dedup: Optional[int] = None,
        ingestion_stats: Optional[Dict[str, object]] = None,
    ) -> None:
        """Populate an IndexFlatIP FAISS index from normalized chunk embeddings."""
        if len(chunks) == 0:
            raise ValueError("Cannot build vector store with zero chunks.")
        if embeddings.shape[0] != len(chunks):
            raise ValueError(
                f"Embeddings count ({embeddings.shape[0]}) does not match chunks ({len(chunks)})."
            )

        vectors = np.ascontiguousarray(embeddings, dtype=np.float32)
        dim = vectors.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(vectors)

        self.index = index
        self.chunks = list(chunks)
        self.manifest = {
            "corpus_fingerprint": corpus_fingerprint,
            "embedding_model": embedding_model,
            "embedding_dimension": dim,
            "requested_dimension": embedding_dimension,
            "num_indexed_chunks": len(chunks),
            "num_total_chunks_before_dedup": total_chunks_before_dedup or len(chunks),
            "sources": sorted({c.source for c in chunks}),
            "built_at_utc": datetime.now(timezone.utc).isoformat(),
            "ingestion_stats": ingestion_stats or {},
        }
        logger.info(
            "Built FAISS IndexFlatIP with %d vectors (dim=%d, model=%s)",
            len(chunks),
            dim,
            embedding_model,
        )

    def save(self, directory: Path) -> None:
        """Persist FAISS index, chunk metadata JSON, and manifest to disk."""
        if self.index is None or not self.chunks:
            raise RuntimeError("Cannot save an empty vector store.")
        directory.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(directory / INDEX_FILENAME))
        with (directory / CHUNKS_FILENAME).open("w", encoding="utf-8") as f:
            json.dump(
                [c.model_dump() for c in self.chunks],
                f,
                ensure_ascii=False,
                indent=2,
            )
        with (directory / MANIFEST_FILENAME).open("w", encoding="utf-8") as f:
            json.dump(self.manifest, f, ensure_ascii=False, indent=2)
        logger.info("Saved vector store artifacts to %s", directory)

    @classmethod
    def load(cls, directory: Path) -> "FAISSVectorStore":
        """Load persisted FAISS index and chunk metadata from disk."""
        index_path = directory / INDEX_FILENAME
        chunks_path = directory / CHUNKS_FILENAME
        manifest_path = directory / MANIFEST_FILENAME

        if not (index_path.exists() and chunks_path.exists() and manifest_path.exists()):
            raise FileNotFoundError(
                f"Incomplete vector index directory: {directory}"
            )

        index = faiss.read_index(str(index_path))
        with chunks_path.open("r", encoding="utf-8") as f:
            raw_chunks = json.load(f)
        chunks = [DocumentChunk(**item) for item in raw_chunks]
        with manifest_path.open("r", encoding="utf-8") as f:
            manifest = json.load(f)

        if index.ntotal != len(chunks):
            raise ValueError(
                f"Corrupted index: faiss vectors ({index.ntotal}) != metadata ({len(chunks)})."
            )

        return cls(index=index, chunks=chunks, manifest=manifest)

    @classmethod
    def is_compatible(
        cls, directory: Path, expected_fingerprint: str
    ) -> Tuple[bool, str]:
        """Check whether an existing persisted index matches current PDFs & config."""
        manifest_path = directory / MANIFEST_FILENAME
        index_path = directory / INDEX_FILENAME
        chunks_path = directory / CHUNKS_FILENAME

        if not (manifest_path.exists() and index_path.exists() and chunks_path.exists()):
            return False, "index_missing"
        try:
            with manifest_path.open("r", encoding="utf-8") as f:
                manifest = json.load(f)
            if manifest.get("corpus_fingerprint") != expected_fingerprint:
                return False, "fingerprint_mismatch"
            return True, "ok"
        except Exception as exc:
            return False, f"manifest_error:{exc}"

    def search(
        self, query_vector: np.ndarray, top_k: int = 5
    ) -> List[Tuple[DocumentChunk, float]]:
        """Return top-k (chunk, cosine_similarity_score) pairs sorted descending."""
        if self.index is None or self.size == 0:
            return []

        q = np.ascontiguousarray(query_vector, dtype=np.float32)
        if q.ndim == 1:
            q = q.reshape(1, -1)
        if q.shape[1] != self.index.d:
            raise ValueError(
                f"Query embedding dim ({q.shape[1]}) != index dim ({self.index.d})."
            )

        k = min(max(1, top_k), self.size)
        scores, indices = self.index.search(q, k)

        results: List[Tuple[DocumentChunk, float]] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.chunks):
                continue
            results.append((self.chunks[int(idx)], float(score)))
        return results
