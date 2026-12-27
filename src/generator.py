"""Grounded Gemini answer generator orchestrating retrieval, citations, and safety."""

from __future__ import annotations

import time
from typing import List, Optional, Tuple

from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from src.chunking import DocumentChunk
from src.citations import (
    Citation,
    build_citations,
    strip_invalid_markers,
    validate_citations,
)
from src.config import Settings
from src.prompt_templates import (
    ABSTENTION_MESSAGE,
    ACCOUNT_ACTION_NOTICE,
    PROMPT_INJECTION_REFUSAL,
    SYSTEM_PROMPT,
    build_user_prompt,
)
from src.query_processor import ProcessedQuery, process_query
from src.retriever import FinBaseRetriever
from src.utils import get_logger, redact_secrets

logger = get_logger("finbase.generator")

_ABSTENTION_PHRASES = (
    "not available in the current",
    "not available in the finbase",
    "not covered in the current",
    "could not find sufficient information",
    "couldn't find sufficient information",
    "does not contain information",
    "does not contain sufficient information",
    "no information available",
)


class RAGResponse(BaseModel):
    """Structured response object returned to the Streamlit UI and evaluation suite."""

    query: str
    retrieval_query: str
    answer: str
    citations: List[Citation] = Field(default_factory=list)
    retrieved_chunks: List[Tuple[DocumentChunk, float]] = Field(default_factory=list)
    abstained: bool = False
    is_prompt_injection: bool = False
    was_rewritten: bool = False
    top_score: float = 0.0
    model_used: str = ""
    latency_ms: float = 0.0
    error: Optional[str] = None


class GeminiAnswerGenerator:
    """Calls Gemini Flash via google-genai strictly conditioned on retrieved context."""

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-2.5-flash",
        temperature: float = 0.1,
        max_output_tokens: int = 768,
        max_retries: int = 3,
    ) -> None:
        if not api_key or api_key == "your_gemini_api_key_here":
            raise ValueError("A valid GEMINI_API_KEY is required for generation.")
        self.model = model
        self.temperature = temperature
        self.max_output_tokens = max_output_tokens
        self.max_retries = max_retries
        self._client = genai.Client(api_key=api_key)

    def generate(
        self,
        question: str,
        retrieved: List[Tuple[DocumentChunk, float]],
        history: Optional[List[dict]] = None,
    ) -> str:
        """Generate a grounded response using ONLY the supplied retrieved context."""
        user_prompt = build_user_prompt(question, retrieved, history=history)
        config = types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=self.temperature,
            max_output_tokens=self.max_output_tokens,
        )

        last_err: Optional[Exception] = None
        for attempt in range(1, self.max_retries + 1):
            try:
                response = self._client.models.generate_content(
                    model=self.model,
                    contents=user_prompt,
                    config=config,
                )
                text = (response.text or "").strip()
                if text:
                    return text
                raise RuntimeError("Gemini returned an empty response.")
            except Exception as exc:
                last_err = exc
                safe_msg = redact_secrets(str(exc))
                logger.warning(
                    "Generation failed (attempt %d/%d): %s",
                    attempt,
                    self.max_retries,
                    safe_msg[:260],
                )
                if attempt < self.max_retries:
                    from src.embeddings import _extract_retry_delay_seconds
                    wait_s = _extract_retry_delay_seconds(safe_msg, min(2 ** attempt, 8))
                    time.sleep(wait_s)

        raise RuntimeError(
            f"Unable to generate a response right now: {redact_secrets(str(last_err))}"
        )


def _looks_like_abstention(answer_text: str) -> bool:
    lower = (answer_text or "").lower()
    return any(phrase in lower for phrase in _ABSTENTION_PHRASES)


class FinBaseRAGPipeline:
    """End-to-end RAG orchestrator independent of the Streamlit frontend."""

    def __init__(
        self,
        retriever: FinBaseRetriever,
        generator: GeminiAnswerGenerator,
        settings: Settings,
    ) -> None:
        self.retriever = retriever
        self.generator = generator
        self.settings = settings

    def answer(
        self,
        question: str,
        history: Optional[List[dict]] = None,
        top_k: Optional[int] = None,
        similarity_threshold: Optional[float] = None,
    ) -> RAGResponse:
        """Execute full query -> retrieval -> grounded generation -> citation pipeline."""
        start = time.perf_counter()

        processed: ProcessedQuery = process_query(
            question,
            history=history,
            max_length=self.settings.max_input_length,
            api_key=self.settings.gemini_api_key if self.settings.has_api_key else None,
            rewrite_model=self.settings.gemini_model,
        )

        if not processed.is_valid:
            return RAGResponse(
                query=question,
                retrieval_query="",
                answer=processed.error_message,
                abstained=True,
                model_used=self.generator.model,
                latency_ms=round((time.perf_counter() - start) * 1000, 1),
                error=processed.error_message,
            )

        if processed.is_prompt_injection:
            return RAGResponse(
                query=processed.sanitized_query,
                retrieval_query="",
                answer=PROMPT_INJECTION_REFUSAL,
                abstained=True,
                is_prompt_injection=True,
                model_used=self.generator.model,
                latency_ms=round((time.perf_counter() - start) * 1000, 1),
            )

        # Perform semantic retrieval against the FAISS index.
        retrieval = self.retriever.retrieve(
            processed.retrieval_query,
            top_k=top_k or self.settings.top_k,
            similarity_threshold=(
                similarity_threshold
                if similarity_threshold is not None
                else self.settings.similarity_threshold
            ),
            source_hints=processed.source_hints,
        )

        # Safe abstention when no chunk meets relevance threshold.
        if not retrieval.items or retrieval.is_low_confidence:
            msg = ABSTENTION_MESSAGE
            if processed.is_account_action_request:
                msg = f"{ACCOUNT_ACTION_NOTICE}\n\n{ABSTENTION_MESSAGE}"
            return RAGResponse(
                query=processed.sanitized_query,
                retrieval_query=processed.retrieval_query,
                answer=msg,
                citations=[],
                retrieved_chunks=[],
                abstained=True,
                was_rewritten=processed.was_rewritten,
                top_score=retrieval.raw_top_score,
                model_used=self.generator.model,
                latency_ms=round((time.perf_counter() - start) * 1000, 1),
            )

        # Build verified citations strictly from retrieved chunk metadata.
        available_citations = build_citations(retrieval.items)

        try:
            raw_answer = self.generator.generate(
                processed.sanitized_query,
                retrieval.items,
                history=history[-self.settings.max_history_turns * 2 :]
                if history
                else None,
            )
        except Exception as exc:
            safe_err = redact_secrets(str(exc))
            logger.error("RAG generation error: %s", safe_err)
            return RAGResponse(
                query=processed.sanitized_query,
                retrieval_query=processed.retrieval_query,
                answer=(
                    "I encountered a temporary error while contacting the AI service. "
                    "Please try again in a moment."
                ),
                citations=[],
                retrieved_chunks=retrieval.items,
                abstained=True,
                was_rewritten=processed.was_rewritten,
                top_score=retrieval.raw_top_score,
                model_used=self.generator.model,
                latency_ms=round((time.perf_counter() - start) * 1000, 1),
                error=safe_err,
            )

        # Validate citation markers and drop any hallucinated [S#] references.
        used_citations, invalid_ids = validate_citations(raw_answer, available_citations)
        cleaned_answer = strip_invalid_markers(raw_answer, invalid_ids)

        abstained = _looks_like_abstention(cleaned_answer)
        if abstained:
            # Do not attach irrelevant citations when the assistant abstained.
            used_citations = []

        if processed.is_account_action_request and "don't have access" not in cleaned_answer.lower():
            cleaned_answer = f"{ACCOUNT_ACTION_NOTICE}\n\n{cleaned_answer}"

        return RAGResponse(
            query=processed.sanitized_query,
            retrieval_query=processed.retrieval_query,
            answer=cleaned_answer,
            citations=used_citations,
            retrieved_chunks=retrieval.items,
            abstained=abstained,
            was_rewritten=processed.was_rewritten,
            top_score=retrieval.raw_top_score,
            model_used=self.generator.model,
            latency_ms=round((time.perf_counter() - start) * 1000, 1),
        )
