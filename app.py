"""FinBase AI Customer Support Assistant — Streamlit Web Application."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.ingest_documents import build_or_load_vector_store
from src.config import Settings, get_settings
from src.embeddings import GeminiEmbeddingClient
from src.generator import FinBaseRAGPipeline, GeminiAnswerGenerator, RAGResponse
from src.retriever import FinBaseRetriever
from src.utils import redact_secrets

st.set_page_config(
    page_title="FinBase AI Support",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Tasteful dark-navy / white FinTech styling with blue accents.
st.markdown(
    """
    <style>
        /* Global font & canvas */
        .stApp {
            background-color: #F4F7FB;
            color: #0F172A;
        }
        /* Dark navy sidebar */
        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0B192C 0%, #0F2544 100%);
            color: #E2E8F0;
        }
        section[data-testid="stSidebar"] * {
            color: #E2E8F0 !important;
        }
        section[data-testid="stSidebar"] .stButton > button {
            background-color: #1E3A5F;
            color: #FFFFFF !important;
            border: 1px solid #3B82F6;
            border-radius: 8px;
            font-weight: 600;
            width: 100%;
        }
        section[data-testid="stSidebar"] .stButton > button:hover {
            background-color: #2563EB;
            border-color: #60A5FA;
        }
        /* Hero header banner */
        .finbase-hero {
            background: linear-gradient(135deg, #0B192C 0%, #153462 60%, #1D4ED8 100%);
            color: #FFFFFF;
            padding: 1.35rem 1.75rem;
            border-radius: 14px;
            margin-bottom: 1.1rem;
            box-shadow: 0 6px 20px rgba(15, 23, 42, 0.14);
        }
        .finbase-hero h1 {
            color: #FFFFFF !important;
            font-size: 1.75rem;
            font-weight: 700;
            margin: 0 0 0.25rem 0;
            letter-spacing: -0.02em;
        }
        .finbase-hero p {
            color: #CBD5E1 !important;
            font-size: 0.96rem;
            margin: 0;
        }
        /* Brand badge in sidebar */
        .sidebar-brand {
            font-size: 1.4rem;
            font-weight: 800;
            letter-spacing: -0.02em;
            color: #FFFFFF !important;
            margin-bottom: 0.1rem;
        }
        .sidebar-sub {
            font-size: 0.78rem;
            color: #93C5FD !important;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            margin-bottom: 1rem;
        }
        /* Metric pill in sidebar */
        .kb-card {
            background: rgba(255, 255, 255, 0.08);
            border: 1px solid rgba(147, 197, 253, 0.22);
            border-radius: 10px;
            padding: 0.75rem 0.9rem;
            margin-bottom: 0.65rem;
        }
        .kb-label {
            font-size: 0.75rem;
            color: #93C5FD !important;
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }
        .kb-value {
            font-size: 1.15rem;
            font-weight: 700;
            color: #FFFFFF !important;
        }
        /* Example prompt buttons */
        div[data-testid="stHorizontalBlock"] .stButton > button {
            background-color: #FFFFFF;
            color: #0F2544;
            border: 1px solid #CBD5E1;
            border-radius: 10px;
            padding: 0.55rem 0.85rem;
            font-size: 0.86rem;
            font-weight: 500;
            text-align: left;
            height: 100%;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
            transition: all 0.15s ease;
        }
        div[data-testid="stHorizontalBlock"] .stButton > button:hover {
            border-color: #2563EB;
            color: #1D4ED8;
            background-color: #EFF6FF;
        }
        /* Citations box */
        .citation-box {
            background-color: #EFF6FF;
            border-left: 4px solid #2563EB;
            border-radius: 0 8px 8px 0;
            padding: 0.7rem 0.95rem;
            margin-top: 0.65rem;
            font-size: 0.88rem;
            color: #0F172A;
        }
        .citation-title {
            font-weight: 700;
            color: #1E3A8A;
            margin-bottom: 0.3rem;
        }
        .citation-item {
            margin: 0.2rem 0;
            color: #1E293B;
        }
        /* Disclaimer footer */
        .disclaimer-banner {
            background-color: #F1F5F9;
            border: 1px solid #CBD5E1;
            border-radius: 8px;
            padding: 0.6rem 0.9rem;
            font-size: 0.82rem;
            color: #475569;
            margin-top: 0.5rem;
            margin-bottom: 0.8rem;
        }
        /* Bottom chat input bar — crisp white surface with high-contrast dark text */
        div[data-testid="stBottom"],
        div[data-testid="stBottom"] > div,
        div[data-testid="stBottomBlockContainer"] {
            background-color: #F4F7FB !important;
        }
        div[data-testid="stChatInput"] {
            background-color: #FFFFFF !important;
            border: 1.5px solid #CBD5E1 !important;
            border-radius: 14px !important;
            box-shadow: 0 2px 10px rgba(15, 23, 42, 0.08) !important;
        }
        div[data-testid="stChatInput"]:focus-within {
            border-color: #2563EB !important;
            box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.16) !important;
        }
        div[data-testid="stChatInput"] > div,
        div[data-testid="stChatInput"] form,
        div[data-testid="stChatInput"] [data-baseweb="base-input"],
        div[data-testid="stChatInput"] [data-baseweb="textarea"] {
            background-color: #FFFFFF !important;
            color: #0F172A !important;
        }
        div[data-testid="stChatInput"] textarea,
        div[data-testid="stChatInput"] input,
        div[data-testid="stChatInput"] [contenteditable="true"] {
            background-color: #FFFFFF !important;
            color: #0F172A !important;
            -webkit-text-fill-color: #0F172A !important;
            caret-color: #2563EB !important;
            font-size: 0.96rem !important;
        }
        div[data-testid="stChatInput"] textarea::placeholder,
        div[data-testid="stChatInput"] input::placeholder {
            color: #64748B !important;
            -webkit-text-fill-color: #64748B !important;
            opacity: 1 !important;
        }
        div[data-testid="stChatInput"] button {
            background-color: #2563EB !important;
            color: #FFFFFF !important;
            border-radius: 10px !important;
        }
        div[data-testid="stChatInput"] button svg {
            fill: #FFFFFF !important;
            color: #FFFFFF !important;
        }
        div[data-testid="stChatInput"] button:disabled {
            background-color: #E2E8F0 !important;
            color: #64748B !important;
        }
        div[data-testid="stChatInput"] button:disabled svg {
            fill: #64748B !important;
            color: #64748B !important;
        }
        /* Keep sidebar dark navy buttons unaffected by general chat/widget colors */
        section[data-testid="stSidebar"] div[data-testid="stMarkdownContainer"] p {
            color: #E2E8F0 !important;
        }
        /* Rewrite chip */
        .rewrite-note {
            font-size: 0.78rem;
            color: #475569;
            font-style: italic;
            margin-bottom: 0.3rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

EXAMPLE_QUESTIONS: List[str] = [
    "What is the minimum fixed deposit amount?",
    "What is the UPI daily transaction limit?",
    "What is the foreclosure charge for a personal loan?",
    "How much cashback does the FinBase Neo Credit Card provide?",
    "What documents are accepted for KYC?",
    "What happens if a UPI transaction fails but money is debited?",
]


@st.cache_resource(show_spinner="Initializing FinBase knowledge base & FAISS index...")
def load_rag_resources(
    gemini_model: str,
    embedding_model: str,
    embedding_dim: int,
    top_k: int,
    similarity_threshold: float,
    temperature: float,
) -> tuple[FinBaseRAGPipeline, dict]:
    """Load/build FAISS index once and reuse across sessions via Streamlit caching."""
    settings = get_settings()
    settings.gemini_model = gemini_model
    settings.gemini_embedding_model = embedding_model
    settings.embedding_dimension = embedding_dim
    settings.top_k = top_k
    settings.similarity_threshold = similarity_threshold
    settings.gemini_temperature = temperature

    store, manifest = build_or_load_vector_store(settings, force_rebuild=False)
    embedder = GeminiEmbeddingClient(
        api_key=settings.gemini_api_key,
        model=settings.gemini_embedding_model,
        output_dimensionality=settings.embedding_dimension,
    )
    retriever = FinBaseRetriever(
        vector_store=store,
        embedder=embedder,
        top_k=settings.top_k,
        similarity_threshold=settings.similarity_threshold,
    )
    generator = GeminiAnswerGenerator(
        api_key=settings.gemini_api_key,
        model=settings.gemini_model,
        temperature=settings.gemini_temperature,
    )
    pipeline = FinBaseRAGPipeline(retriever=retriever, generator=generator, settings=settings)
    return pipeline, manifest


def render_citations(citations: List[dict]) -> None:
    """Display verifiable source citations below an assistant answer."""
    if not citations:
        return
    items_html = "".join(
        f'<div class="citation-item">• {line}</div>' for line in citations
    )
    st.markdown(
        f'<div class="citation-box">'
        f'<div class="citation-title">Sources</div>'
        f"{items_html}"
        f"</div>",
        unsafe_allow_html=True,
    )


def render_retrieved_context(chunks: List[dict]) -> None:
    """Render expandable retrieved-context viewer with metadata and similarity scores."""
    if not chunks:
        return
    with st.expander(f"View retrieved knowledge base context ({len(chunks)} passages)"):
        for idx, ch in enumerate(chunks, start=1):
            page_str = (
                f"Page {ch['page']}"
                if ch["page"] == ch["page_end"]
                else f"Pages {ch['page']}–{ch['page_end']}"
            )
            st.markdown(
                f"**[S{idx}] {ch['document_title']}** (`{ch['source']}`)  \n"
                f"Section: `{ch['section']}` | {page_str} | "
                f"Similarity: `{ch['score']:.3f}` | Chunk ID: `{ch['chunk_id']}`"
            )
            st.text(ch["text"])
            if idx < len(chunks):
                st.divider()


def _serialize_response(resp: RAGResponse) -> dict:
    return {
        "role": "assistant",
        "content": resp.answer,
        "citations": [c.format_line() for c in resp.citations],
        "chunks": [
            {
                "chunk_id": chunk.chunk_id,
                "source": chunk.source,
                "document_title": chunk.document_title,
                "section": chunk.section,
                "page": chunk.page,
                "page_end": chunk.page_end,
                "score": score,
                "text": chunk.text,
            }
            for chunk, score in resp.retrieved_chunks
        ],
        "was_rewritten": resp.was_rewritten,
        "retrieval_query": resp.retrieval_query,
        "abstained": resp.abstained,
        "latency_ms": resp.latency_ms,
    }


def main() -> None:
    settings: Settings = get_settings()

    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "pending_question" not in st.session_state:
        st.session_state.pending_question = None

    # --- Sidebar ---
    with st.sidebar:
        st.markdown('<div class="sidebar-brand">FinBase AI</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="sidebar-sub">Customer Support Assistant</div>',
            unsafe_allow_html=True,
        )
        st.divider()

        st.markdown("### Knowledge Base")
        kb_docs_placeholder = st.empty()
        kb_chunks_placeholder = st.empty()

        st.markdown(
            f"""
            <div class="kb-card">
                <div class="kb-label">Generation Model</div>
                <div class="kb-value" style="font-size:0.95rem;">{settings.gemini_model}</div>
            </div>
            <div class="kb-card">
                <div class="kb-label">Embedding Model</div>
                <div class="kb-value" style="font-size:0.9rem;">{settings.gemini_embedding_model}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.divider()
        if st.button("Clear Conversation", use_container_width=True):
            st.session_state.messages = []
            st.session_state.pending_question = None
            st.rerun()

        st.divider()
        st.markdown("### About")
        st.caption(
            "Retrieval-Augmented Generation (RAG) assistant grounded strictly in "
            "six official FinBase policy documents: Fixed Deposits & Wealth, "
            "UPI & Payments, Credit Cards, Savings Accounts, Personal Loans, "
            "and KYC & Security."
        )
        st.caption("Vector Store: FAISS (cosine similarity via IndexFlatIP)")

    # --- Main Header ---
    st.markdown(
        """
        <div class="finbase-hero">
            <h1>FinBase AI Support</h1>
            <p>Grounded answers on Fixed Deposits, UPI &amp; Refunds, Credit Cards, Savings Accounts, Personal Loans, and KYC &amp; Security — backed by official policy citations.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="disclaimer-banner">'
        "<strong>Disclaimer:</strong> Responses are generated from the FinBase knowledge base "
        "and are intended for informational customer support. Please refer to the official "
        "policy documents for authoritative terms."
        "</div>",
        unsafe_allow_html=True,
    )

    # Graceful setup guidance when GEMINI_API_KEY is not configured.
    if not settings.has_api_key:
        kb_docs_placeholder.markdown(
            '<div class="kb-card"><div class="kb-label">Indexed Documents</div>'
            '<div class="kb-value">6 PDFs (pending key)</div></div>',
            unsafe_allow_html=True,
        )
        kb_chunks_placeholder.markdown(
            '<div class="kb-card"><div class="kb-label">Indexed Chunks</div>'
            '<div class="kb-value">Awaiting setup</div></div>',
            unsafe_allow_html=True,
        )
        st.warning(
            "**Gemini API key not configured.** Add `GEMINI_API_KEY` to your local `.env` file "
            "or to **Streamlit Community Cloud → App Settings → Secrets** to start using "
            "FinBase AI Support."
        )
        with st.expander("Setup instructions", expanded=True):
            st.markdown(
                """
                **Local setup:**
                1. Copy `.env.example` to `.env`
                2. Set `GEMINI_API_KEY=your_key_here`
                3. Restart Streamlit: `streamlit run app.py`

                **Streamlit Community Cloud:**
                Open **Settings → Secrets** and add:
                ```toml
                GEMINI_API_KEY = "your_key_here"
                GEMINI_MODEL = "gemini-2.5-flash"
                GEMINI_EMBEDDING_MODEL = "gemini-embedding-001"
                ```
                """
            )
        return

    # Initialize cached RAG pipeline.
    try:
        pipeline, manifest = load_rag_resources(
            gemini_model=settings.gemini_model,
            embedding_model=settings.gemini_embedding_model,
            embedding_dim=settings.embedding_dimension,
            top_k=settings.top_k,
            similarity_threshold=settings.similarity_threshold,
            temperature=settings.gemini_temperature,
        )
    except Exception as exc:
        st.error(
            "Unable to initialize the FinBase knowledge base index right now: "
            f"{redact_secrets(str(exc))}"
        )
        return

    num_docs = len(manifest.get("sources", []))
    num_chunks = int(manifest.get("num_indexed_chunks", 0))
    total_before_dedup = int(manifest.get("num_total_chunks_before_dedup", num_chunks))

    kb_docs_placeholder.markdown(
        f"""
        <div class="kb-card">
            <div class="kb-label">Indexed Documents</div>
            <div class="kb-value">{num_docs} Policy PDFs</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    kb_chunks_placeholder.markdown(
        f"""
        <div class="kb-card">
            <div class="kb-label">Unique Indexed Chunks</div>
            <div class="kb-value">{num_chunks} <span style="font-size:0.75rem;font-weight:400;">(of {total_before_dedup} total)</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Welcome section & quick-start example questions when chat is empty.
    if not st.session_state.messages:
        st.markdown("#### Welcome! Try asking one of these questions:")
        row1 = st.columns(3)
        row2 = st.columns(3)
        for col, q in zip(row1 + row2, EXAMPLE_QUESTIONS):
            with col:
                if st.button(q, key=f"ex_{hash(q)}", use_container_width=True):
                    st.session_state.pending_question = q
                    st.rerun()

    # Render conversation history.
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            if msg["role"] == "assistant" and msg.get("was_rewritten"):
                st.markdown(
                    f'<div class="rewrite-note">Follow-up search query: “{msg["retrieval_query"]}”</div>',
                    unsafe_allow_html=True,
                )
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                render_citations(msg.get("citations", []))
                render_retrieved_context(msg.get("chunks", []))

    # Accept input either from chat box or example button click.
    user_input = st.chat_input("Ask a question about FinBase products, fees, limits, or policies...")
    if not user_input and st.session_state.pending_question:
        user_input = st.session_state.pending_question
        st.session_state.pending_question = None

    if user_input:
        history_snapshot: List[Dict[str, str]] = [
            {"role": m["role"], "content": m["content"]}
            for m in st.session_state.messages
        ]

        st.session_state.messages.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)

        with st.chat_message("assistant"):
            with st.spinner("Searching FinBase policy documents and generating grounded answer..."):
                response = pipeline.answer(user_input, history=history_snapshot)

            if response.was_rewritten:
                st.markdown(
                    f'<div class="rewrite-note">Follow-up search query: “{response.retrieval_query}”</div>',
                    unsafe_allow_html=True,
                )
            st.markdown(response.answer)

            serialized = _serialize_response(response)
            render_citations(serialized["citations"])
            render_retrieved_context(serialized["chunks"])

        st.session_state.messages.append(serialized)


if __name__ == "__main__":
    main()
