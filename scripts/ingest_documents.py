"""CLI ingestion pipeline: loads all 6 FinBase PDFs, chunks them, builds FAISS index."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.chunking import chunk_pages
from src.config import Settings, get_settings
from src.document_loader import load_all_pdfs
from src.embeddings import GeminiEmbeddingClient
from src.utils import compute_corpus_fingerprint, get_logger, redact_secrets
from src.vector_store import FAISSVectorStore

logger = get_logger("finbase.ingest")


def build_or_load_vector_store(
    settings: Settings,
    force_rebuild: bool = False,
) -> tuple[FAISSVectorStore, dict]:
    """Load compatible FAISS index from disk or rebuild from committed PDFs."""
    pdf_paths = sorted(settings.data_dir.glob("*.pdf"), key=lambda p: p.name)
    if not pdf_paths:
        raise FileNotFoundError(f"No PDFs found in {settings.data_dir}")

    fingerprint = compute_corpus_fingerprint(
        pdf_paths=pdf_paths,
        embedding_model=settings.gemini_embedding_model,
        embedding_dimension=settings.embedding_dimension,
        chunk_target_tokens=settings.chunk_target_tokens,
        chunk_overlap_tokens=settings.chunk_overlap_tokens,
        deduplicate_boilerplate=settings.deduplicate_boilerplate,
    )

    if not force_rebuild:
        compatible, reason = FAISSVectorStore.is_compatible(
            settings.index_dir, fingerprint
        )
        if compatible:
            logger.info("Loaded compatible cached FAISS index from %s", settings.index_dir)
            store = FAISSVectorStore.load(settings.index_dir)
            return store, {"rebuilt": False, "reason": "cache_hit", **store.manifest}
        logger.info("Rebuilding FAISS index (reason: %s)", reason)

    if not settings.has_api_key:
        raise ValueError(
            "GEMINI_API_KEY is missing. Configure it in .env or Streamlit secrets "
            "before building embeddings."
        )

    pages, summary = load_all_pdfs(settings.data_dir)
    canonical_chunks, all_chunks = chunk_pages(
        pages,
        target_tokens=settings.chunk_target_tokens,
        overlap_tokens=settings.chunk_overlap_tokens,
        deduplicate_boilerplate=settings.deduplicate_boilerplate,
    )

    embedder = GeminiEmbeddingClient(
        api_key=settings.gemini_api_key,
        model=settings.gemini_embedding_model,
        output_dimensionality=settings.embedding_dimension,
    )
    embeddings = embedder.embed_documents([c.text for c in canonical_chunks])

    ingestion_stats = summary.model_dump()
    ingestion_stats["total_chunks_before_dedup"] = len(all_chunks)
    ingestion_stats["indexed_canonical_chunks"] = len(canonical_chunks)
    ingestion_stats["dedup_saved_chunks"] = len(all_chunks) - len(canonical_chunks)

    store = FAISSVectorStore()
    store.build(
        chunks=canonical_chunks,
        embeddings=embeddings,
        corpus_fingerprint=fingerprint,
        embedding_model=settings.gemini_embedding_model,
        embedding_dimension=settings.embedding_dimension,
        total_chunks_before_dedup=len(all_chunks),
        ingestion_stats=ingestion_stats,
    )
    store.save(settings.index_dir)
    return store, {"rebuilt": True, "reason": "built", **store.manifest}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ingest FinBase PDFs and build the FAISS vector index."
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force rebuild even if cached index matches current PDFs.",
    )
    parser.add_argument(
        "--inspect-only",
        action="store_true",
        help="Inspect PDF extraction and chunking without calling Gemini embeddings.",
    )
    args = parser.parse_args()

    settings = get_settings()

    if args.inspect_only:
        pages, summary = load_all_pdfs(settings.data_dir)
        canonical_chunks, all_chunks = chunk_pages(
            pages,
            target_tokens=settings.chunk_target_tokens,
            overlap_tokens=settings.chunk_overlap_tokens,
            deduplicate_boilerplate=settings.deduplicate_boilerplate,
        )
        output = {
            "ingestion_summary": summary.model_dump(),
            "total_chunks_before_dedup": len(all_chunks),
            "canonical_chunks": len(canonical_chunks),
            "by_source": {},
            "sample_chunks": [
                {
                    "chunk_id": c.chunk_id,
                    "source": c.source,
                    "section": c.section,
                    "page": c.page,
                    "content_type": c.content_type,
                    "tokens": c.token_estimate,
                    "duplicate_count": c.duplicate_count,
                }
                for c in canonical_chunks[:10]
            ],
        }
        for c in canonical_chunks:
            src_stat = output["by_source"].setdefault(  # type: ignore[union-attr]
                c.source, {"canonical": 0, "policy": 0, "table": 0, "faq": 0, "exclusion": 0}
            )
            src_stat["canonical"] += 1
            src_stat[c.content_type] = src_stat.get(c.content_type, 0) + 1
        print(json.dumps(output, indent=2, ensure_ascii=False))
        return

    try:
        store, info = build_or_load_vector_store(settings, force_rebuild=args.force)
        print(
            json.dumps(
                {
                    "status": "ok",
                    "rebuilt": info.get("rebuilt"),
                    "indexed_chunks": store.size,
                    "embedding_model": info.get("embedding_model"),
                    "embedding_dimension": info.get("embedding_dimension"),
                    "sources": info.get("sources"),
                    "ingestion_stats": info.get("ingestion_stats"),
                },
                indent=2,
                ensure_ascii=False,
            )
        )
    except Exception as exc:
        logger.error("Ingestion failed: %s", redact_secrets(str(exc)))
        sys.exit(1)


if __name__ == "__main__":
    main()
