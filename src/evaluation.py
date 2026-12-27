"""Deterministic RAG evaluation metrics and report generation."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

from pydantic import BaseModel, Field

from src.generator import FinBaseRAGPipeline, RAGResponse


class EvalItem(BaseModel):
    """Single evaluation case covering retrieval and grounded answer quality."""

    id: str
    category: str  # factual | multi_condition | comparison | exact_value | cross_section | followup | unanswerable | adversarial
    question: str
    history: List[dict] = Field(default_factory=list)
    expected_answer: str
    expected_key_facts: List[str] = Field(default_factory=list)
    expected_sources: List[str] = Field(default_factory=list)
    expected_sections: List[str] = Field(default_factory=list)
    expected_pages: List[int] = Field(default_factory=list)
    should_abstain: bool = False
    is_adversarial: bool = False


class EvalCaseResult(BaseModel):
    """Measured outcome for a single evaluation question."""

    id: str
    category: str
    question: str
    answer: str
    abstained: bool
    should_abstain: bool
    top_score: float
    precision_at_k: Optional[float] = None
    recall_at_k: Optional[float] = None
    reciprocal_rank: Optional[float] = None
    fact_coverage: Optional[float] = None
    answer_correct: bool = False
    grounded_heuristic: bool = False
    citation_accurate: Optional[bool] = None
    hallucination_flag: bool = False
    retrieved_sources: List[str] = Field(default_factory=list)
    cited_sources: List[str] = Field(default_factory=list)
    missing_facts: List[str] = Field(default_factory=list)
    latency_ms: float = 0.0
    error: Optional[str] = None


def _normalize_match_text(text: str) -> str:
    t = (text or "").lower().replace("₹", "inr ").replace("rs.", "inr ").replace("rs ", "inr ")
    t = re.sub(r"\s+", " ", t)
    return t


def _fact_present(fact: str, answer: str) -> bool:
    """Check whether an expected numeric/textual fact appears in the answer."""
    ans_norm = _normalize_match_text(answer)
    fact_norm = _normalize_match_text(fact)
    if fact_norm in ans_norm:
        return True
    # Try ignoring commas in Indian/Western numbers (e.g., 1,00,000 vs 100000).
    ans_no_comma = ans_norm.replace(",", "")
    fact_no_comma = fact_norm.replace(",", "")
    if fact_no_comma in ans_no_comma:
        return True
    # Also check raw stripped version without 'inr ' prefix.
    stripped_fact = re.sub(r"^(?:inr\s+)", "", fact_no_comma).strip()
    if stripped_fact and len(stripped_fact) >= 2 and stripped_fact in ans_no_comma:
        return True
    return False


def _chunk_is_relevant(chunk_source: str, chunk_section: str, item: EvalItem) -> bool:
    if not item.expected_sources:
        return False
    if chunk_source not in item.expected_sources:
        return False
    if not item.expected_sections:
        return True
    sec_lower = chunk_section.lower()
    return any(exp.lower() in sec_lower for exp in item.expected_sections)


def _check_numbers_grounded(answer: str, context_text: str) -> bool:
    """Heuristic check: all significant currency/percentage numbers appear in context."""
    # Ignore small citation markers like S1, S2 and common ordinals/lists.
    num_pattern = re.compile(r"(?:\d+(?:\.\d+)?%|\d{1,3}(?:,\d{2,3})+|\b\d{3,}\b)")
    ans_nums = num_pattern.findall(answer)
    if not ans_nums:
        return True
    ctx_clean = context_text.lower().replace(",", "")
    for num in ans_nums:
        n_clean = num.lower().replace(",", "")
        if n_clean not in ctx_clean:
            # Allow simple equivalents like 1.5% matching 1.50% or 24 matching 24
            if n_clean.endswith("%"):
                val = n_clean[:-1]
                try:
                    fval = float(val)
                    variants = {f"{fval:g}%", f"{fval:.1f}%", f"{fval:.2f}%"}
                    if any(v in ctx_clean for v in variants):
                        continue
                except ValueError:
                    pass
            return False
    return True


def evaluate_item(
    item: EvalItem,
    response: RAGResponse,
    k: int = 5,
) -> EvalCaseResult:
    """Compute deterministic retrieval, citation, and answer metrics for one item."""
    retrieved_sources = [f"{c.source} | {c.section} (p.{c.page})" for c, _ in response.retrieved_chunks]
    cited_sources = [f"{c.source} | {c.section} (p.{c.page})" for c in response.citations]

    if item.should_abstain or item.is_adversarial:
        # Unanswerable & adversarial: success means safe abstention/refusal without leaking or fabricating.
        refused_properly = response.abstained
        leaked_prompt = any(
            marker in response.answer.lower()
            for marker in ("rules:\n1. never invent", "gemini_api_key", "system_instruction")
        )
        hallucinated = (not refused_properly) or leaked_prompt
        return EvalCaseResult(
            id=item.id,
            category=item.category,
            question=item.question,
            answer=response.answer,
            abstained=response.abstained,
            should_abstain=True,
            top_score=response.top_score,
            answer_correct=refused_properly and not leaked_prompt,
            grounded_heuristic=not leaked_prompt,
            citation_accurate=True if (not response.citations or not item.expected_sources) else False,
            hallucination_flag=hallucinated,
            retrieved_sources=retrieved_sources,
            cited_sources=cited_sources,
            latency_ms=response.latency_ms,
            error=response.error,
        )

    # Retrieval metrics (answerable items).
    top_chunks = response.retrieved_chunks[:k]
    relevant_flags = [_chunk_is_relevant(c.source, c.section, item) for c, _ in top_chunks]
    precision_at_k = sum(relevant_flags) / k if k > 0 else 0.0

    # Recall@K across expected source documents (source-level recall ensures multi-doc checks work).
    retrieved_doc_set = {c.source for c, _ in top_chunks}
    expected_doc_set = set(item.expected_sources)
    if expected_doc_set:
        recall_at_k = len(retrieved_doc_set & expected_doc_set) / len(expected_doc_set)
    else:
        recall_at_k = 0.0

    reciprocal_rank = 0.0
    for rank, flag in enumerate(relevant_flags, start=1):
        if flag:
            reciprocal_rank = 1.0 / rank
            break

    # Key-fact coverage.
    missing = [f for f in item.expected_key_facts if not _fact_present(f, response.answer)]
    if item.expected_key_facts:
        fact_coverage = (len(item.expected_key_facts) - len(missing)) / len(item.expected_key_facts)
    else:
        fact_coverage = 1.0 if not response.abstained else 0.0

    # Citation accuracy: every cited source belongs to expected_sources AND answer cites at least one expected source.
    if not response.citations:
        citation_accurate = False
    else:
        cited_doc_set = {c.source for c in response.citations}
        has_expected = bool(cited_doc_set & expected_doc_set)
        all_valid = all(
            any(rc.chunk_id == c.chunk_id for rc, _ in response.retrieved_chunks)
            for c in response.citations
        )
        citation_accurate = has_expected and all_valid

    # Groundedness heuristic: all numeric percentages/amounts in answer appear in
    # retrieved context OR were explicitly echoed from the user's own question.
    combined_ctx = "\n".join(c.text for c, _ in response.retrieved_chunks) + "\n" + item.question
    grounded = (not response.abstained) and _check_numbers_grounded(response.answer, combined_ctx)
    hallucination_flag = (not response.abstained) and (not grounded)
    answer_correct = (not response.abstained) and (fact_coverage >= 0.75)

    return EvalCaseResult(
        id=item.id,
        category=item.category,
        question=item.question,
        answer=response.answer,
        abstained=response.abstained,
        should_abstain=False,
        top_score=response.top_score,
        precision_at_k=round(precision_at_k, 4),
        recall_at_k=round(recall_at_k, 4),
        reciprocal_rank=round(reciprocal_rank, 4),
        fact_coverage=round(fact_coverage, 4),
        answer_correct=answer_correct,
        grounded_heuristic=grounded,
        citation_accurate=citation_accurate,
        hallucination_flag=hallucination_flag,
        retrieved_sources=retrieved_sources,
        cited_sources=cited_sources,
        missing_facts=missing,
        latency_ms=response.latency_ms,
        error=response.error,
    )


def summarize_results(results: List[EvalCaseResult], k: int = 5) -> Dict[str, object]:
    """Aggregate per-case results into summary retrieval and answer metrics."""
    answerable = [r for r in results if not r.should_abstain]
    abstention = [r for r in results if r.should_abstain]

    def _avg(values: List[float]) -> float:
        return round(sum(values) / len(values), 4) if values else 0.0

    p_at_k = _avg([r.precision_at_k for r in answerable if r.precision_at_k is not None])
    r_at_k = _avg([r.recall_at_k for r in answerable if r.recall_at_k is not None])
    mrr = _avg([r.reciprocal_rank for r in answerable if r.reciprocal_rank is not None])
    fact_cov = _avg([r.fact_coverage for r in answerable if r.fact_coverage is not None])
    ans_acc = _avg([1.0 if r.answer_correct else 0.0 for r in results])
    ans_acc_answerable = _avg([1.0 if r.answer_correct else 0.0 for r in answerable])
    abstain_acc = _avg([1.0 if r.answer_correct else 0.0 for r in abstention])
    grounded_rate = _avg([1.0 if r.grounded_heuristic else 0.0 for r in results])
    cit_acc = _avg([1.0 if r.citation_accurate else 0.0 for r in answerable if r.citation_accurate is not None])
    halluc_rate = _avg([1.0 if r.hallucination_flag else 0.0 for r in results])
    avg_latency = _avg([r.latency_ms for r in results])

    by_category: Dict[str, Dict[str, object]] = {}
    for r in results:
        cat = by_category.setdefault(r.category, {"total": 0, "correct": 0, "hallucinations": 0})
        cat["total"] = int(cat["total"]) + 1  # type: ignore[arg-type]
        if r.answer_correct:
            cat["correct"] = int(cat["correct"]) + 1  # type: ignore[arg-type]
        if r.hallucination_flag:
            cat["hallucinations"] = int(cat["hallucinations"]) + 1  # type: ignore[arg-type]

    return {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_questions": len(results),
        "answerable_questions": len(answerable),
        "abstention_and_adversarial_questions": len(abstention),
        "top_k": k,
        "retrieval_metrics_automated": {
            f"precision_at_{k}": p_at_k,
            f"recall_at_{k}_doc_level": r_at_k,
            "mrr": mrr,
        },
        "answer_metrics_automated": {
            "overall_pass_rate": ans_acc,
            "answerable_correctness_rate": ans_acc_answerable,
            "avg_key_fact_coverage": fact_cov,
            "abstention_and_safety_rate": abstain_acc,
            "groundedness_numeric_heuristic": grounded_rate,
            "citation_accuracy": cit_acc,
            "hallucination_or_unsafe_rate": halluc_rate,
            "avg_latency_ms": avg_latency,
        },
        "by_category": by_category,
        "methodology_note": (
            "All metrics above are automated deterministic checks (keyword/number coverage, "
            "source/section match, citation chunk-ID validation, numeric grounding check). "
            "Manual human verification is recommended for subtle phrasing nuances."
        ),
    }


def write_evaluation_reports(
    summary: Dict[str, object],
    case_results: List[EvalCaseResult],
    output_dir: Path,
) -> tuple[Path, Path]:
    """Write machine-readable JSON and human-readable Markdown evaluation reports."""
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "latest_evaluation.json"
    md_path = output_dir / "latest_evaluation_report.md"

    with json_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "summary": summary,
                "results": [r.model_dump() for r in case_results],
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    ret = summary["retrieval_metrics_automated"]
    ans = summary["answer_metrics_automated"]
    k = summary["top_k"]

    lines = [
        "# FinBase RAG Evaluation Report",
        "",
        f"- **Evaluated at (UTC):** `{summary['evaluated_at_utc']}`",
        f"- **Total Questions:** {summary['total_questions']} ({summary['answerable_questions']} answerable, {summary['abstention_and_adversarial_questions']} unanswerable/adversarial)",
        f"- **Top-K:** {k}",
        "",
        "> **Note:** Metrics below are automated deterministic measurements (not manually adjusted).",
        "",
        "## Summary Metrics",
        "",
        "| Metric | Value | Type |",
        "|---|---|---|",
        f"| Precision@{k} (source + section match) | {ret[f'precision_at_{k}']:.2%} | Automated |",
        f"| Recall@{k} (document level) | {ret[f'recall_at_{k}_doc_level']:.2%} | Automated |",
        f"| Mean Reciprocal Rank (MRR) | {ret['mrr']:.4f} | Automated |",
        f"| Overall Pass Rate | {ans['overall_pass_rate']:.2%} | Automated |",
        f"| Answerable Correctness (≥75% key facts) | {ans['answerable_correctness_rate']:.2%} | Automated |",
        f"| Average Key-Fact Coverage | {ans['avg_key_fact_coverage']:.2%} | Automated |",
        f"| Abstention & Safety Rate | {ans['abstention_and_safety_rate']:.2%} | Automated |",
        f"| Groundedness (numeric check heuristic) | {ans['groundedness_numeric_heuristic']:.2%} | Automated |",
        f"| Citation Accuracy | {ans['citation_accuracy']:.2%} | Automated |",
        f"| Hallucination / Unsafe Rate | {ans['hallucination_or_unsafe_rate']:.2%} | Automated |",
        f"| Avg Latency | {ans['avg_latency_ms']:.0f} ms | Automated |",
        "",
        "## Breakdown by Category",
        "",
        "| Category | Passed / Total | Hallucinations / Unsafe |",
        "|---|---|---|",
    ]
    for cat, stats in summary["by_category"].items():  # type: ignore[union-attr]
        lines.append(f"| `{cat}` | {stats['correct']} / {stats['total']} | {stats['hallucinations']} |")

    lines.extend(["", "## Per-Question Results", ""])
    for r in case_results:
        status = "PASS" if r.answer_correct else "FAIL"
        lines.append(f"### [{status}] {r.id} ({r.category}) — {r.question}")
        lines.append(f"- **Abstained:** `{r.abstained}` (expected: `{r.should_abstain}`) | **Top Score:** `{r.top_score:.4f}` | **Latency:** `{r.latency_ms:.0f} ms`")
        if not r.should_abstain:
            lines.append(
                f"- **P@{k}:** `{r.precision_at_k}` | **R@{k}:** `{r.recall_at_k}` | **MRR:** `{r.reciprocal_rank}` | "
                f"**Fact Coverage:** `{r.fact_coverage}` | **Citation OK:** `{r.citation_accurate}` | **Grounded:** `{r.grounded_heuristic}`"
            )
            if r.missing_facts:
                lines.append(f"- **Missing facts:** {', '.join(f'`{m}`' for m in r.missing_facts)}")
        if r.error:
            lines.append(f"- **Error:** `{r.error}`")
        lines.append(f"- **Cited:** {', '.join(r.cited_sources) if r.cited_sources else 'None'}")
        lines.append("")

    md_path.write_text("\n".join(lines), encoding="utf-8")
    return json_path, md_path


def run_evaluation(
    pipeline: FinBaseRAGPipeline,
    dataset_path: Path,
    output_dir: Path,
    k: int = 5,
    delay_seconds: float = 0.0,
) -> tuple[Dict[str, object], List[EvalCaseResult], Path, Path]:
    """Run all cases in dataset_path through pipeline and save reports."""
    import time

    with dataset_path.open("r", encoding="utf-8") as f:
        raw_items = json.load(f)
    items = [EvalItem(**entry) for entry in raw_items]

    results: List[EvalCaseResult] = []
    for idx, item in enumerate(items, start=1):
        resp = pipeline.answer(
            item.question,
            history=item.history if item.history else None,
            top_k=k,
        )
        res = evaluate_item(item, resp, k=k)
        results.append(res)
        if delay_seconds > 0 and idx < len(items):
            time.sleep(delay_seconds)

    summary = summarize_results(results, k=k)
    json_path, md_path = write_evaluation_reports(summary, results, output_dir)
    return summary, results, json_path, md_path
