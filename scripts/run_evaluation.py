"""CLI script to evaluate the FinBase RAG pipeline and write reports."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.ingest_documents import build_or_load_vector_store
from src.config import EVAL_DIR, EVAL_RESULTS_DIR, get_settings
from src.embeddings import GeminiEmbeddingClient
from src.evaluation import run_evaluation
from src.generator import FinBaseRAGPipeline, GeminiAnswerGenerator
from src.retriever import FinBaseRetriever
from src.utils import get_logger, redact_secrets

logger = get_logger("finbase.eval_runner")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run FinBase RAG evaluation suite.")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=EVAL_DIR / "evaluation_dataset.json",
        help="Path to evaluation JSON dataset.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=EVAL_RESULTS_DIR,
        help="Directory for generated evaluation reports.",
    )
    parser.add_argument("--top-k", type=int, default=5, help="Top-K retrieval depth.")
    parser.add_argument(
        "--delay",
        type=float,
        default=0.5,
        help="Delay in seconds between evaluation queries to avoid rate limits.",
    )
    args = parser.parse_args()

    settings = get_settings()
    if not settings.has_api_key:
        logger.error("GEMINI_API_KEY is required to run evaluation.")
        sys.exit(1)

    try:
        store, _ = build_or_load_vector_store(settings, force_rebuild=False)
        embedder = GeminiEmbeddingClient(
            api_key=settings.gemini_api_key,
            model=settings.gemini_embedding_model,
            output_dimensionality=settings.embedding_dimension,
        )
        retriever = FinBaseRetriever(
            vector_store=store,
            embedder=embedder,
            top_k=args.top_k,
            similarity_threshold=settings.similarity_threshold,
        )
        generator = GeminiAnswerGenerator(
            api_key=settings.gemini_api_key,
            model=settings.gemini_model,
            temperature=settings.gemini_temperature,
        )
        pipeline = FinBaseRAGPipeline(retriever, generator, settings)

        logger.info("Running evaluation on %s ...", args.dataset)
        summary, _, json_path, md_path = run_evaluation(
            pipeline=pipeline,
            dataset_path=args.dataset,
            output_dir=args.output_dir,
            k=args.top_k,
            delay_seconds=args.delay,
        )
        print(json.dumps(summary, indent=2))
        logger.info("Saved JSON report: %s", json_path)
        logger.info("Saved Markdown report: %s", md_path)
    except Exception as exc:
        logger.error("Evaluation failed: %s", redact_secrets(str(exc)))
        sys.exit(1)


if __name__ == "__main__":
    main()
