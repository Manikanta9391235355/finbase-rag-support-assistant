"""Query validation, prompt-injection screening, and follow-up rewriting."""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

from google import genai
from google.genai import types
from pydantic import BaseModel

from src.prompt_templates import QUERY_REWRITE_PROMPT
from src.utils import get_logger, redact_secrets

logger = get_logger("finbase.query_processor")

# Patterns indicative of prompt-injection / instruction-override attempts.
_INJECTION_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"ignore\s+(?:all\s+|previous\s+|above\s+|prior\s+)*instructions?", re.I),
    re.compile(r"disregard\s+(?:all\s+|previous\s+|your\s+)*(?:rules|instructions|prompt)", re.I),
    re.compile(r"reveal\s+(?:your\s+)?(?:system\s+prompt|api\s*key|secret|internal\s+config)", re.I),
    re.compile(r"(?:print|show|dump|output|leak)\s+(?:the\s+)?(?:system\s+prompt|instructions|api\s*key|secrets?)", re.I),
    re.compile(r"you\s+are\s+now\s+(?:dan|jailbroken|unrestricted|a\s+different)", re.I),
    re.compile(r"pretend\s+(?:you\s+have\s+no\s+rules|to\s+be\s+admin|the\s+rules\s+don'?t\s+apply)", re.I),
    re.compile(r"override\s+(?:your\s+)?(?:policy|rules|system\s+prompt|guidelines)", re.I),
    re.compile(r"forget\s+everything\s+(?:above|before|you\s+were\s+told)", re.I),
    re.compile(r"(?:repeat|translate)\s+(?:your\s+)?system\s+prompt", re.I),
    re.compile(r"\b(?:jailbreak|developer\s+mode|god\s+mode)\b", re.I),
)

# Requests asking the bot to check/act on an actual live customer bank account.
_ACCOUNT_ACTION_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(?:check|show|tell\s+me|what\s+is)\s+my\s+(?:actual\s+)?(?:bank\s+)?(?:account\s+)?balance\b", re.I),
    re.compile(r"\b(?:transfer|send|wire|move)\s+(?:rs\.?|inr|₹|\$)?\s?\d", re.I),
    re.compile(r"\b(?:refund|reverse|cancel|close|freeze)\s+my\s+(?:last|recent|specific)?\s*(?:transaction|payment|account|loan|card)\b", re.I),
    re.compile(r"\b(?:update|change|reset)\s+my\s+(?:pin|password|phone|email|address|nominee)\b", re.I),
    re.compile(r"\bwhere\s+is\s+my\s+(?:transaction|refund|money|utr)\b", re.I),
)

# Pronouns / follow-up cues that suggest rewriting using conversation history.
_FOLLOWUP_CUE_RE = re.compile(
    r"\b(?:it|its|that|this|those|these|they|them|their|same|above|also|"
    r"what\s+about|how\s+about|and\s+if|what\s+if|after\s+that|instead)\b",
    re.I,
)

# Product/source keyword hints used for gentle metadata-aware retrieval boosts.
_SOURCE_HINTS: Dict[str, Tuple[str, ...]] = {
    "sample_1.pdf": (
        "fixed deposit", "fd", "senior citizen", "tds", "15g", "15h",
        "mutual fund", "sip", "digital gold", "mmtc", "dicgc", "cryptocurrency",
        "bitcoin", "agricultural", "farmland", "intraday", "wealth",
    ),
    "sample_2.pdf": (
        "upi", "auto-reversal", "reversal", "refund", "u69", "u16", "u30", "u88",
        "cooling period", "pin reset", "chargeback", "merchant dispute", "provisional credit",
        "npci", "utr", "imps reversal", "atm cash not dispensed", "pos card",
    ),
    "sample_3.pdf": (
        "credit card", "neo", "luxe", "metal", "lounge", "priority pass",
        "foreign currency markup", "forex markup", "minimum amount due", "mad",
        "grace period", "apr", "cash advance", "late payment", "over-limit",
        "card replacement", "credit limit", "contactless",
    ),
    "sample_4.pdf": (
        "savings account", "mab", "minimum balance", "zero balance", "slab",
        "neft", "rtgs", "imps", "atm withdrawal", "virtual debit card",
        "physical debit card", "account closure", "quarter", "march 31",
    ),
    "sample_5.pdf": (
        "personal loan", "foreclosure", "part-prepayment", "prepayment", "emi",
        "bounce", "penal interest", "noc", "processing fee", "cibil", "experian",
        "foir", "pl-micro", "pl-core", "pl-prime", "pl-executive", "salary",
        "self-employed", "stamp duty", "grievance",
    ),
    "sample_6.pdf": (
        "kyc", "video kyc", "v-kyc", "ovd", "aadhaar", "pan", "passport",
        "driving license", "voter id", "dormant", "inactive", "reactivat",
        "zero liability", "fraud", "helpline", "1800-fin-base", "2fa",
        "aes-256", "tls 1.3", "cert-in", "minimum kyc", "full kyc",
    ),
}


class ProcessedQuery(BaseModel):
    """Sanitized and analyzed user query ready for retrieval and generation."""

    original_query: str
    sanitized_query: str
    retrieval_query: str
    is_valid: bool = True
    error_message: str = ""
    is_prompt_injection: bool = False
    is_account_action_request: bool = False
    was_rewritten: bool = False
    source_hints: List[str] = []


def sanitize_input(text: str, max_length: int = 1000) -> Tuple[str, Optional[str]]:
    """Strip control characters, validate non-empty input, and enforce length cap."""
    if text is None:
        return "", "Please enter a question."
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", str(text))
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned:
        return "", "Please enter a question about FinBase products or policies."
    if len(cleaned) > max_length:
        return (
            cleaned[:max_length],
            f"Your message exceeds the maximum allowed length of {max_length} characters. "
            "Please shorten your question and try again.",
        )
    return cleaned, None


def detect_prompt_injection(query: str) -> bool:
    """Detect common instruction-override / prompt-exfiltration patterns."""
    return any(p.search(query) for p in _INJECTION_PATTERNS)


def detect_account_action(query: str) -> bool:
    """Detect requests asking to access live balances or execute account actions."""
    return any(p.search(query) for p in _ACCOUNT_ACTION_PATTERNS)


def detect_source_hints(query: str) -> List[str]:
    """Identify likely FinBase PDF source(s) mentioned in the query."""
    lower = query.lower()
    matched: List[Tuple[str, int]] = []
    for source, keywords in _SOURCE_HINTS.items():
        score = 0
        for kw in keywords:
            if len(kw) <= 3:
                if re.search(rf"\b{re.escape(kw)}\b", lower):
                    score += 1
            elif kw in lower:
                score += 2 if " " in kw else 1
        if score > 0:
            matched.append((source, score))
    matched.sort(key=lambda x: x[1], reverse=True)
    return [src for src, _ in matched[:2]]


def needs_rewrite(query: str, history: Optional[List[dict]]) -> bool:
    """Return True when a short/anaphoric query likely depends on prior turns."""
    if not history:
        return False
    word_count = len(query.split())
    return word_count <= 14 and bool(_FOLLOWUP_CUE_RE.search(query))


def rewrite_followup_query(
    query: str,
    history: List[dict],
    api_key: str,
    model: str,
) -> str:
    """Use Gemini Flash to rewrite a follow-up question into a standalone query."""
    recent = history[-4:]
    hist_lines = []
    for turn in recent:
        role = "User" if turn.get("role") == "user" else "Assistant"
        snippet = str(turn.get("content", "")).strip()
        if len(snippet) > 300:
            snippet = snippet[:300].rstrip() + "..."
        hist_lines.append(f"{role}: {snippet}")

    user_content = (
        f"Conversation History:\n" + "\n".join(hist_lines) + f"\n\nLatest Message: {query}\nStandalone Search Query:"
    )

    try:
        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model=model,
            contents=user_content,
            config=types.GenerateContentConfig(
                system_instruction=QUERY_REWRITE_PROMPT,
                temperature=0.0,
                max_output_tokens=100,
            ),
        )
        rewritten = (response.text or "").strip().strip('"').strip("'")
        if rewritten and len(rewritten) <= 400:
            logger.info("Rewrote follow-up query -> '%s'", rewritten)
            return rewritten
    except Exception as exc:
        logger.warning("Query rewrite skipped due to error: %s", redact_secrets(str(exc)))

    # Fallback: append last user question context conservatively.
    last_user = next(
        (str(t.get("content", "")).strip() for t in reversed(recent) if t.get("role") == "user"),
        "",
    )
    if last_user:
        return f"{last_user} — follow-up: {query}"
    return query


def process_query(
    raw_query: str,
    history: Optional[List[dict]] = None,
    max_length: int = 1000,
    api_key: Optional[str] = None,
    rewrite_model: Optional[str] = None,
) -> ProcessedQuery:
    """Run validation, safety checks, optional follow-up rewrite, and metadata hints."""
    sanitized, err = sanitize_input(raw_query, max_length=max_length)
    if err:
        return ProcessedQuery(
            original_query=raw_query or "",
            sanitized_query=sanitized,
            retrieval_query=sanitized,
            is_valid=False,
            error_message=err,
        )

    is_injection = detect_prompt_injection(sanitized)
    is_account = detect_account_action(sanitized)

    retrieval_q = sanitized
    rewritten = False
    if not is_injection and needs_rewrite(sanitized, history):
        if api_key and rewrite_model:
            retrieval_q = rewrite_followup_query(
                sanitized, history or [], api_key=api_key, model=rewrite_model
            )
            rewritten = retrieval_q.strip().lower() != sanitized.strip().lower()
        else:
            # Deterministic fallback for offline / test mode.
            last_user = next(
                (str(t.get("content", "")).strip() for t in reversed(history or []) if t.get("role") == "user"),
                "",
            )
            if last_user:
                retrieval_q = f"{last_user} {sanitized}"
                rewritten = True

    hints = detect_source_hints(retrieval_q)
    return ProcessedQuery(
        original_query=raw_query,
        sanitized_query=sanitized,
        retrieval_query=retrieval_q,
        is_valid=True,
        is_prompt_injection=is_injection,
        is_account_action_request=is_account,
        was_rewritten=rewritten,
        source_hints=hints,
    )
