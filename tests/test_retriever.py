"""Tests for AdvisorRetriever — client filtering and MMR diversity."""
import pytest
from langchain_core.documents import Document

from core.retriever import AdvisorRetriever, _jaccard, _deduplicate
from tests.conftest import make_doc


# ---------------------------------------------------------------------------
# Client-ID filtering
# ---------------------------------------------------------------------------

class TestClientFiltering:
    def test_retrieve_filters_by_client_id(self, retriever: AdvisorRetriever, vector_store):
        """Documents for client_b must not appear in results filtered to client_a."""
        docs_a = [
            make_doc(
                f"Client Alpha portfolio statement quarter {i}. Stocks bonds equities growth value.",
                doc_id=f"doc_a_{i}",
                client_id="client_a",
                idx=i,
            )
            for i in range(4)
        ]
        docs_b = [
            make_doc(
                f"Client Beta financial report period {i}. Assets liabilities income expenses.",
                doc_id=f"doc_b_{i}",
                client_id="client_b",
                idx=i,
            )
            for i in range(4)
        ]
        vector_store.add_documents(docs_a + docs_b)

        results = retriever.retrieve("portfolio statement", client_id="client_a", top_k=10)
        assert results, "Expected at least one result for client_a"
        for doc in results:
            assert doc.metadata["client_id"] == "client_a", (
                f"Got chunk from wrong client: {doc.metadata['client_id']}"
            )

    def test_retrieve_without_client_id_returns_all_clients(self, retriever: AdvisorRetriever, vector_store):
        """Without a client filter, results may include any client's documents."""
        docs_a = [make_doc("Alpha equity growth statement.", doc_id="a1", client_id="client_a")]
        docs_b = [make_doc("Beta bond income report.", doc_id="b1", client_id="client_b")]
        vector_store.add_documents(docs_a + docs_b)

        results = retriever.retrieve("financial report", top_k=10)
        client_ids = {doc.metadata["client_id"] for doc in results}
        assert len(client_ids) >= 1  # at least something returned; both clients eligible


# ---------------------------------------------------------------------------
# MMR diversity
# ---------------------------------------------------------------------------

class TestMMRDiversity:
    def test_mmr_returns_diverse_results(self, retriever: AdvisorRetriever, vector_store):
        """MMR should surface diverse chunks rather than returning 10 near-identical ones."""
        base = "The portfolio returned positive gains this quarter with moderate risk."

        # 10 near-identical chunks
        similar_docs = [
            make_doc(
                f"{base} Period {i}.",  # tiny variation
                doc_id=f"sim_{i}",
                client_id="client_x",
                idx=i,
            )
            for i in range(10)
        ]

        # 2 genuinely diverse chunks
        diverse_docs = [
            make_doc(
                "Fixed income allocation: 40% US Treasuries, 20% municipal bonds, 10% corporate.",
                doc_id="div_0",
                client_id="client_x",
                idx=0,
            ),
            make_doc(
                "Technology sector exposure includes semiconductor, cloud, and AI software companies.",
                doc_id="div_1",
                client_id="client_x",
                idx=1,
            ),
        ]

        vector_store.add_documents(similar_docs + diverse_docs)
        results = retriever.retrieve("portfolio allocation bonds technology", client_id="client_x", top_k=6)

        # At least one diverse chunk should appear given MMR + dedup
        diverse_contents = {d.page_content for d in diverse_docs}
        found_diverse = any(r.page_content in diverse_contents for r in results)
        assert found_diverse, "MMR should surface at least one diverse chunk over repeated near-identical ones"


# ---------------------------------------------------------------------------
# Deduplication unit tests
# ---------------------------------------------------------------------------

class TestDeduplication:
    def test_jaccard_identical_strings(self):
        assert _jaccard("alpha beta gamma", "alpha beta gamma") == pytest.approx(1.0)

    def test_jaccard_no_overlap(self):
        assert _jaccard("alpha beta gamma", "delta epsilon zeta") == pytest.approx(0.0)

    def test_jaccard_partial_overlap(self):
        score = _jaccard("alpha beta gamma delta", "alpha beta epsilon zeta")
        assert 0.0 < score < 1.0

    def test_deduplicate_removes_near_duplicates(self):
        template = "The fund returned twelve percent this year outperforming the benchmark index."
        docs = [
            Document(page_content=template, metadata={"chunk_index": i})
            for i in range(5)
        ]
        result = _deduplicate(docs, threshold=0.85)
        assert len(result) == 1, "All near-duplicates should collapse to one"

    def test_deduplicate_keeps_diverse_docs(self):
        docs = [
            Document(page_content="Equity growth fund exposure large-cap US stocks.", metadata={}),
            Document(page_content="Fixed income treasury bonds municipal coupon yield.", metadata={}),
            Document(page_content="Alternative investments real estate commodities hedge.", metadata={}),
        ]
        result = _deduplicate(docs, threshold=0.85)
        assert len(result) == 3, "Diverse docs should all be kept"


# ---------------------------------------------------------------------------
# Context formatting
# ---------------------------------------------------------------------------

class TestFormatContext:
    def test_format_context_includes_source_header(self, retriever: AdvisorRetriever):
        docs = [make_doc("Chunk content here.", doc_id="d1", idx=0)]
        context = retriever.format_context(docs)
        assert "[Source: d1.pdf, Chunk 0]" in context
        assert "Chunk content here." in context

    def test_format_context_separates_chunks_with_dashes(self, retriever: AdvisorRetriever):
        docs = [make_doc("First chunk.", idx=0), make_doc("Second chunk.", idx=1)]
        context = retriever.format_context(docs)
        assert "---" in context

    def test_format_context_empty_returns_no_docs_message(self, retriever: AdvisorRetriever):
        context = retriever.format_context([])
        assert "No relevant documents" in context
