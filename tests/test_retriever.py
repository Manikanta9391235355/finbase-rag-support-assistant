"""Tests for FAISS vector store persistence, compatibility check, and retriever."""

from pathlib import Path

import numpy as np

from src.chunking import DocumentChunk
from src.embeddings import l2_normalize
from src.retriever import FinBaseRetriever
from src.vector_store import FAISSVectorStore


class _DeterministicEmbedder:
    """Offline mock embedder mapping keywords to orthogonal dimensions."""

    model = "mock-embed-v1"

    def _encode(self, text: str) -> np.ndarray:
        t = text.lower()
        vec = np.array(
            [
                float("foreclosure" in t or "loan" in t),
                float("upi" in t or "refund" in t or "reversal" in t),
                float("kyc" in t or "aadhaar" in t or "pan" in t),
                float("credit card" in t or "neo" in t or "cashback" in t),
                0.05,
            ],
            dtype=np.float32,
        )
        return vec

    def embed_documents(self, texts):
        return l2_normalize(np.vstack([self._encode(t) for t in texts]))

    def embed_query(self, query: str):
        return l2_normalize(self._encode(query).reshape(1, -1))


def _sample_chunks():
    return [
        DocumentChunk(
            chunk_id="c1",
            source="sample_5.pdf",
            document_title="FinBase Personal Loans Master Policy",
            section="Section 6.2: Foreclosure Charges & Rules",
            page=3,
            page_end=3,
            text="Foreclosure charge is 3% before 24 months and 1.5% after 24 months.",
            canonical_signature="sig1",
            content_type="policy",
        ),
        DocumentChunk(
            chunk_id="c2",
            source="sample_2.pdf",
            document_title="FinBase Payments, UPI & Refund Settlement SOP",
            section="Section 2: Failed Transactions and Auto-Reversal",
            page=2,
            page_end=2,
            text="Failed UPI transactions are reversed within T+2 business days.",
            canonical_signature="sig2",
            content_type="policy",
        ),
        DocumentChunk(
            chunk_id="c3",
            source="sample_6.pdf",
            document_title="FinBase KYC Verification Master Document",
            section="Section 2: Officially Valid Documents (OVD)",
            page=2,
            page_end=2,
            text="Accepted OVDs: Aadhaar, PAN, Passport, Driving License, Voter ID.",
            canonical_signature="sig3",
            content_type="policy",
        ),
    ]


def test_vector_store_save_load_and_fingerprint(tmp_path: Path):
    chunks = _sample_chunks()
    embedder = _DeterministicEmbedder()
    embs = embedder.embed_documents([c.text for c in chunks])

    store = FAISSVectorStore()
    store.build(chunks, embs, "fp_abc123", embedder.model, embs.shape[1])
    store.save(tmp_path)

    ok, reason = FAISSVectorStore.is_compatible(tmp_path, "fp_abc123")
    assert ok and reason == "ok"

    bad, reason2 = FAISSVectorStore.is_compatible(tmp_path, "fp_different")
    assert not bad and reason2 == "fingerprint_mismatch"

    loaded = FAISSVectorStore.load(tmp_path)
    assert loaded.size == 3
    assert loaded.chunks[0].source == "sample_5.pdf"


def test_retriever_returns_relevant_chunk_and_abstains_below_threshold():
    chunks = _sample_chunks()
    embedder = _DeterministicEmbedder()
    store = FAISSVectorStore()
    embs = embedder.embed_documents([c.text for c in chunks])
    store.build(chunks, embs, "fp1", embedder.model, embs.shape[1])

    retriever = FinBaseRetriever(store, embedder, top_k=2, similarity_threshold=0.5)

    res = retriever.retrieve("What is the foreclosure charge for a personal loan?")
    assert not res.is_low_confidence
    assert res.items[0][0].source == "sample_5.pdf"

    ooo = retriever.retrieve("Tell me about Mars colonization weather forecasts")
    assert ooo.is_low_confidence
    assert ooo.items == []
