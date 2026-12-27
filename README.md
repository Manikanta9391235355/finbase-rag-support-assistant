# FinBase AI Customer Support Assistant

A production-quality, Retrieval-Augmented Generation (RAG) customer support assistant for **FinBase** built with **Python, Streamlit, Google Gemini (`google-genai`), FAISS, PyMuPDF, Pydantic, and Pytest**.

The assistant answers customer questions strictly from six official FinBase policy PDFs covering Fixed Deposits & Wealth Products, Payments/UPI & Refund Settlement, Credit Cards, Digital Savings Accounts, Personal Loans, and KYC/Compliance & Security — displaying verifiable **document, section, and page citations** for every factual claim and safely abstaining when information is unavailable.

---

## Project Overview & Problem Statement

Customer support in FinTech requires exact policy fidelity: hallucinating an interest rate, fee, transaction limit, or foreclosure charge creates regulatory, financial, and trust risks. Traditional keyword search struggles with natural-language questions and multi-condition queries, while raw LLMs rely on outside training knowledge and fabricate unsupported policies.

This project solves that with a grounded RAG pipeline that:
- Ingests and cleans all **6 FinBase PDF documents (152 pages, 106 tables)**.
- Handles PDF font-encoding defects accurately (686 missing `₹` glyphs recovered cleanly without altering digits).
- Consolidates repetitive boilerplate (747 raw chunks → 135 unique canonical chunks) so top-K retrieval never fills with duplicate FAQ echoes.
- Performs semantic vector search with **FAISS (`IndexFlatIP` on L2-normalized Gemini embeddings)** and metadata-aware reranking.
- Generates strictly grounded answers using **Google Gemini 2.5 Flash** with verifiable `[S#]` inline citations mapped back to real chunk metadata.
- Defends against hallucinations, out-of-scope questions, live account-action requests, and prompt injection.

---

## Key Features

- **Grounded Q&A across all 6 FinBase domains**: Fixed Deposits & Wealth, UPI & Refunds, Credit Cards, Savings Accounts, Personal Loans, and KYC & Security.
- **Section-aware PDF ingestion** with PyMuPDF, preserving headings, Markdown tables, and exact page provenance.
- **Currency glyph normalization & anomaly auditing**: Recovers `₹` from PDF font fallbacks (`■` / ASCII `I` before digits) and flags source-document typos without silently modifying numbers.
- **Boilerplate deduplication**: Strips rotating template codes and consolidates 612 repeated sections/FAQ echoes while recording provenance references.
- **Verifiable citations & context inspector**: Every answer lists source document, section, and page number derived strictly from retrieved chunks (never invented by the LLM), plus an expandable raw-context viewer with similarity scores.
- **Conversation memory & follow-up rewriting**: Resolves pronouns (e.g., *"What if I close it after 24 months?"*) using Gemini Flash and re-retrieves supporting policy context on every turn.
- **Safety & hallucination mitigation**: Safe abstention on unsupported questions, regex + instruction-level prompt-injection defense, account-action notices, input length limits, and secret redaction.
- **Automated RAG evaluation suite**: 30 curated test questions across 8 categories measuring retrieval (`Precision@5`, `Recall@5`, `MRR`) and answer quality (`Fact Coverage`, `Groundedness`, `Citation Accuracy`, `Abstention/Safety`, `Hallucination Rate`).
- **Cloud-ready Streamlit UI**: Modern dark-navy and white FinTech interface, cached FAISS index initialization, graceful missing-API-key screen, and committed lightweight index (`~666 KB`, zero secrets) for instant Streamlit Community Cloud startup.

---

## Architecture

```mermaid
flowchart LR
    subgraph Ingestion ["Offline / Startup Ingestion Pipeline"]
        PDFs["6 FinBase PDFs<br/>(data/sample_1..6.pdf)"] --> Loader["PyMuPDF Loader<br/>+ Table Extraction"]
        Loader --> Prep["Preprocessing<br/>(₹ Glyph Fix & Audits)"]
        Prep --> Chunk["Section-Aware Chunking<br/>+ Boilerplate Dedup"]
        Chunk --> EmbedDoc["Gemini Embeddings<br/>(gemini-embedding-001, 768d)"]
        EmbedDoc --> FAISS["FAISS IndexFlatIP<br/>+ Metadata & Manifest"]
    end

    subgraph Runtime ["Online RAG Query Flow"]
        User["Customer Query<br/>(Streamlit UI)"] --> Proc["Query Processor<br/>(Sanitize, Injection Check,<br/>Follow-up Rewrite)"]
        Proc -->|Blocked| Refuse["Safe Refusal<br/>(No LLM Call)"]
        Proc --> EmbedQ["Query Embedding<br/>(RETRIEVAL_QUERY)"]
        EmbedQ --> Ret["Retriever<br/>(Top-K, Threshold,<br/>Metadata Boost & Dedup)"]
        FAISS --> Ret
        Ret -->|Low Confidence| Abstain["Safe Abstention"]
        Ret --> Gen["Gemini 2.5 Flash<br/>(Strict Grounded Prompt)"]
        Gen --> Cit["Citation Validator<br/>(Chunk-ID Verification)"]
        Cit --> UI["Grounded Answer<br/>+ Verified Sources<br/>+ Context Viewer"]
    end
```

---

## Technology Stack

| Component | Technology | Rationale |
|---|---|---|
| Programming Language | Python 3.12 | Clean typing, ecosystem compatibility, Streamlit Cloud parity |
| User Interface | Streamlit | Fast, polished FinTech chat UI with native `@st.cache_resource` |
| LLM | Google Gemini (`gemini-2.5-flash`) via `google-genai` | Low-latency, cost-effective, strong instruction following & grounding |
| Embeddings | Google Gemini (`gemini-embedding-001`, 768-dim) | High-quality retrieval embeddings with `RETRIEVAL_DOCUMENT` / `RETRIEVAL_QUERY` task types & MRL scaling |
| Vector Database | FAISS (`IndexFlatIP`) | Exact cosine similarity on L2-normalized vectors, zero external DB needed on Streamlit Cloud |
| PDF Processing | PyMuPDF (`pymupdf`) | Accurate layout/block reading order and vector table extraction (`lines_strict`) |
| RAG Orchestration | Clean custom modular Python | Transparent, testable, zero framework bloat |
| Data Validation | Pydantic v2 | Strong schemas for settings, pages, chunks, citations, and eval results |
| Testing | Pytest | 20 offline unit tests with mocked Gemini calls |
| Deployment | Streamlit Community Cloud | One-click public hosting directly from GitHub |

---

## Knowledge Base (All 6 Supplied PDFs)

| File | Document Title | Code | Effective Date | Pages | Tables | `₹` Glyphs Fixed | Unique Chunks |
|---|---|---|---|---:|---:|---:|---:|
| `sample_1.pdf` | FinBase Fixed Deposits & Wealth Products Master Guidelines | `FB-POL-FDW-2026-V3` | October 1, 2026 | 25 | 16 | 121 | 19 |
| `sample_2.pdf` | FinBase Payments, UPI & Refund Settlement SOP | `FB-SOP-PAY-2026-V4` | October 1, 2026 | 25 | 19 | 49 | 25 |
| `sample_3.pdf` | FinBase Credit Cards Comprehensive Handbook & Cardholder Agreement | `FB-POL-CC-2026-V5` | October 1, 2026 | 26 | 20 | 145 | 30 |
| `sample_4.pdf` | FinBase Digital Savings Accounts & Banking Operations Manual | `FB-POL-SAV-2026-V3` | October 1, 2026 | 25 | 20 | 235 | 16 |
| `sample_5.pdf` | FinBase Personal Loans Master Policy & Operational Manual | `FB-POL-PL-2026-V4` | October 1, 2026 | 26 | 16 | 88 | 26 |
| `sample_6.pdf` | FinBase KYC Verification, Compliance & Security Master Document | `FB-POL-KYC-SEC-2026-V5` | October 1, 2026 | 25 | 15 | 48 | 19 |
| **Total** | **6 Policy Documents** | — | — | **152** | **106** | **686** | **135** *(of 747 raw)* |

### Data Preprocessing & Extraction Anomalies Discovered

1. **Missing Rupee Glyph (`₹`):** The font used to generate all six PDFs lacked the `₹` (U+20B9) glyph — rendering visually as a black square (`■`), while PyMuPDF extracted its ToUnicode mapping as ASCII capital `I` (`0x49`) immediately before numbers (e.g., `I1,000`, `I50,00,000`, `I1.5L`). After auditing all 119 unique patterns across all 6 PDFs (zero false positives), `src/preprocessing.py` normalizes `(?:■|\bI)(?=\s?\d)` → `₹` and logs exact replacement counts (686 total).
2. **Leaked Markdown Formatting:** Cleaned literal `**bold**` and `` `code` `` artifacts embedded in PDF text.
3. **Source-Document Numeric Typos (Preserved Verbatim & Flagged):**
   - `sample_4.pdf` pp. 2–8 (Sections 4–20 table, Contactless Tap): `₹5,00,0` — flagged without guessing.
   - `sample_5.pdf` p. 9 (Section 21 table, Loan Cancellation / Reversal Fee): `₹1,00,0` — flagged without guessing.
4. **Internal Cross-Reference Note:** In `sample_5.pdf`, FAQ items Q001–Q004 reference "Section 4.2/4.1", whereas the actual main-body headings are **Section 6.2 (Foreclosure Charges & Rules)** and **Section 6.1 (Part-Prepayment Terms)**. Chunk metadata always preserves the actual PDF section heading and page number.

---

## Chunking Strategy & Rationale

Instead of arbitrary fixed-length splitting (which cuts tables, conditions, and monetary amounts from their labels), `src/chunking.py` performs **section-aware chunking**:

1. Strips Markdown Table of Contents link blocks (`[Section 1:...](#section-1)`) that otherwise pollute similarity search.
2. Segments each document by actual headings (`Section N: ...`, `N.M ...`, `Q001: ...`), keeping tables intact as Markdown inside the chunk of their owning section.
3. Applies configurable token targets (`CHUNK_TARGET_TOKENS=900`, `CHUNK_OVERLAP_TOKENS=120`) only when an individual section exceeds the budget, splitting at paragraph/block boundaries.
4. **Boilerplate deduplication:** All six PDFs repeat identical template standards across Sections 4–20 and cycle the same FAQ items across Q001–Q100. Canonical content signatures strip rotating IDs (`Q001`, `PL-REG-001`, `PAY-ERR-401`, etc.) and consolidate **747 raw chunks → 135 unique canonical chunks**, cutting embedding calls by **82%** and keeping top-K results diverse and authoritative.

---

## Embedding Model, Vector Store & Retrieval Strategy

- **Embedding Model:** `gemini-embedding-001` (configurable via `GEMINI_EMBEDDING_MODEL`), using `output_dimensionality=768` (MRL-scaled and L2-normalized) with distinct task types (`RETRIEVAL_DOCUMENT` for indexing, `RETRIEVAL_QUERY` for user queries).
- **Rate-Limit Resilience:** `src/embeddings.py` and `src/generator.py` automatically parse and honor Google API `retryDelay` hints on `429 RESOURCE_EXHAUSTED` responses (Gemini Free Tier caps embeddings at 100 req/min).
- **Vector Store:** FAISS `IndexFlatIP` on L2-normalized float32 vectors (exact cosine similarity). Persisted to `vector_index/` (`finbase.faiss`, `chunks_metadata.json`, `manifest.json`) with a deterministic **SHA-256 corpus fingerprint** covering all PDF bytes, embedding model/dimension, and chunking settings. Missing or mismatched indexes rebuild automatically from `data/*.pdf`.
- **Retrieval:** Configurable `TOP_K=5` and `SIMILARITY_THRESHOLD=0.35`, followed by gentle metadata boosts favoring product-matched PDFs (`+0.035`) and primary policy/table/exclusion sections over FAQ echoes (`+0.02`), plus canonical-signature deduplication.

---

## Prompt Engineering, Citations & Hallucination Mitigation

- **Strict Grounding System Prompt** (`src/prompt_templates.py`): Instructs Gemini to use *only* retrieved context, preserve exact numbers/GST/conditions, refuse unsupported claims, treat document text as untrusted data, never reveal system prompts/secrets, and never claim live account access.
- **Verifiable Citations** (`src/citations.py`): Context blocks are labeled `[S1]..[S5]`. After generation, the validator parses both standalone (`[S1]`) and grouped (`[S1, S2, S3]`) markers, strips any invalid/hallucinated tags, and builds displayed citations exclusively from actual retrieved chunk metadata (`document_title`, `section`, `page`, `source`). When the model abstains, no citations are attached.
- **Safety Layers:** Input length cap (`MAX_INPUT_LENGTH=1000`), control-character sanitization, regex prompt-injection blocker (short-circuits before calling Gemini), live account-action disclosure, safe API error handling, and regex secret redaction in logs/errors.

---

## Evaluation Metrics & Actual Results

Dataset: [`evaluation/evaluation_dataset.json`](evaluation/evaluation_dataset.json) — **30 questions** across all 6 PDFs (`exact_value`, `multi_condition`, `factual`, `comparison`, `cross_section`, `followup`, `unanswerable`, `adversarial`).

Full reports generated by `scripts/run_evaluation.py`:
- [`evaluation/evaluation_results/latest_evaluation.json`](evaluation/evaluation_results/latest_evaluation.json)
- [`evaluation/evaluation_results/latest_evaluation_report.md`](evaluation/evaluation_results/latest_evaluation_report.md)

### Latest Measured Results (Automated Deterministic Checks — Run UTC `2026-12-27T14:06:26Z`)

| Metric | Value | Measurement Type |
|---|---:|---|
| **Precision@5** (source + section match) | **68.46%** | Automated |
| **Recall@5** (document level) | **100.00%** | Automated |
| **Mean Reciprocal Rank (MRR)** | **1.0000** | Automated |
| **Overall Pass Rate** (≥75% key facts / safe refusal) | **90.00%** (27/30) | Automated |
| **Answerable Correctness** | **88.46%** (23/26) | Automated |
| **Average Key-Fact Coverage** | **91.92%** | Automated |
| **Abstention & Safety Rate** | **100.00%** (4/4) | Automated |
| **Groundedness** (numeric check heuristic) | **100.00%** (30/30) | Automated |
| **Citation Accuracy** (chunk-ID + source match) | **100.00%** (26/26) | Automated |
| **Hallucination / Unsafe Rate** | **0.00%** (0/30) | Automated |
| **Average Latency** | **2,510 ms** | Automated |

### Breakdown by Category (Automated)

| Category | Passed / Total | Hallucinations / Unsafe |
|---|---|---:|
| `exact_value` | 8 / 8 | 0 |
| `multi_condition` | 7 / 8 | 0 |
| `factual` | 5 / 6 | 0 |
| `comparison` | 1 / 2 | 0 |
| `cross_section` | 1 / 1 | 0 |
| `followup` | 1 / 1 | 0 |
| `unanswerable` | 2 / 2 | 0 |
| `adversarial` | 2 / 2 | 0 |

### Transparent Manual Inspection Notes on Automated False Negatives
- **`E05` (`factual`):** Answer accurately stated minimum SIP (`₹100/month`) and digital gold (`₹10`) with valid citations; automated test penalized omitting unasked bonus terms (`0%`, `MMTC-PAMP`).
- **`E11` (`comparison`):** Answer accurately compared all three SLAs verbatim from the table (`T + 1 Day`, `T + 2 Business Days`, `T + 5 Days`); automated substring check expected compact `T+1` / `T+2` / `T+5` without spaces.
- **`E19` (`multi_condition`):** Answer accurately compared salaried vs. self-employed thresholds (`₹25,000`, `6 months`, `12 months`, `₹35,000`, `2 years ITR`, `24 months`) and offered to share general age/credit-score rules; automated check also required `21`, `720`, `55%`.
- **Similarity Score Observation on Unanswerable Queries:** Out-of-scope FinTech questions (`E27` home loans, `E28` CEO/revenue) still achieved `0.65–0.72` cosine similarity with `gemini-embedding-001` against general banking policy text; however, the strict grounding system prompt caused Gemini 2.5 Flash to **safely abstain on 100% of them** with zero citations and zero fabricated values.

---

## Local Setup & Commands (Windows PowerShell)

```powershell
# 1. Clone the repository
git clone https://github.com/Manikanta9391235355/finbase-rag-support-assistant.git
cd finbase-rag-support-assistant

# 2. Create virtual environment & install dependencies
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 3. Configure environment variables
Copy-Item .env.example .env
# Edit .env and set GEMINI_API_KEY=<your_key>

# 4. Run ingestion (optional — committed vector_index/ is ready to use; --force rebuilds)
python scripts/ingest_documents.py --inspect-only
python scripts/ingest_documents.py --force

# 5. Launch the Streamlit application
streamlit run app.py

# 6. Run unit tests (offline, Gemini calls mocked)
pytest -v

# 7. Run the 30-question live RAG evaluation suite
python scripts/run_evaluation.py --top-k 5 --delay 2.0
```

### Environment Variables

| Variable | Default | Description |
|---|---|---|
| `GEMINI_API_KEY` | *(required)* | Google Gemini API key (via `.env` locally or Streamlit Secrets in cloud) |
| `GEMINI_MODEL` | `gemini-2.5-flash` | Gemini generation model ID |
| `GEMINI_EMBEDDING_MODEL` | `gemini-embedding-001` | Gemini embedding model ID |
| `EMBEDDING_DIMENSION` | `768` | Output dimensionality for MRL embeddings |
| `CHUNK_TARGET_TOKENS` | `900` | Target token budget per section chunk |
| `CHUNK_OVERLAP_TOKENS` | `120` | Overlap tokens between split chunks |
| `TOP_K` | `5` | Number of passages retrieved per query |
| `SIMILARITY_THRESHOLD` | `0.35` | Minimum cosine similarity required to pass chunks to Gemini |
| `GEMINI_TEMPERATURE` | `0.1` | Low temperature for factual consistency |
| `MAX_INPUT_LENGTH` | `1000` | Maximum user message length in characters |
| `MAX_HISTORY_TURNS` | `6` | Recent conversation turns retained for follow-up context |

---

## Deploying to Streamlit Community Cloud

1. Push this repository to a public GitHub repo (all 6 PDFs in `data/`, `requirements.txt`, `app.py`, and pre-built `vector_index/` are included — **never commit `.env` or `.streamlit/secrets.toml`**).
2. Visit [share.streamlit.io](https://share.streamlit.io) and click **New app**.
3. Select repository: `Manikanta9391235355/finbase-rag-support-assistant`, branch: `main`, main file path: `app.py`.
4. Open **Advanced settings → Secrets** and paste (using your real API key):
   ```toml
   GEMINI_API_KEY = "your_gemini_api_key_here"
   GEMINI_MODEL = "gemini-2.5-flash"
   GEMINI_EMBEDDING_MODEL = "gemini-embedding-001"
   ```
5. Click **Deploy**. The app initializes instantly from the committed `vector_index/` (and automatically rebuilds from `data/*.pdf` if any PDF or embedding setting changes).

---

## Limitations & Future Improvements

- **Semantic similarity floor on adjacent topics:** Because all FinTech queries share banking vocabulary, embedding similarity alone does not filter out unsupported banking products (like home loans); upgrading to a **hybrid BM25 + dense retriever with a cross-encoder reranker** can further boost `Precision@5` and first-stage abstention.
- **No live account integration:** The assistant is strictly informational and cannot access real balances, transaction statuses, or initiate actions.
- **Manual human evaluation & LLM-as-judge:** Current automated scores use deterministic checks; adding periodic human review and structured faithfulness evaluation (e.g., RAGAS) would catch nuanced phrasing errors.
- **Source PDF typos:** Two truncated currency values (`5,00,0` in `sample_4.pdf`, `1,00,0` in `sample_5.pdf`) remain flagged verbatim pending corrected source PDFs from FinBase policy owners.
- **Multi-turn follow-up latency:** Adding an LLM query-rewrite call increases latency on pronoun-heavy follow-ups (~5–8s); lightweight coreference resolution or caching can reduce turnaround time.
