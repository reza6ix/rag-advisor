"""Tests for DocumentProcessor — chunking, metadata, and text cleaning."""
import pytest
from unittest.mock import MagicMock, patch

from core.document_processor import DocumentProcessor
from utils.text_cleaner import clean_pdf_text


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------

class TestChunkDocument:
    def test_chunk_document_produces_correct_overlap(self, document_processor: DocumentProcessor):
        """Chunks from a long text should overlap by approximately chunk_overlap chars."""
        # 5000-char text of repeated sentences
        sentence = "The portfolio grew steadily this quarter driven by equity returns. "
        text = sentence * (5000 // len(sentence) + 1)
        text = text[:5000]

        chunks = document_processor.chunk_document(text, doc_id="doc1", metadata={"filename": "test.pdf", "client_id": "c1"})

        assert len(chunks) >= 2, "Expected multiple chunks for 5000-char text"

        # Verify overlap: end of chunk[i] should appear near the start of chunk[i+1]
        overlaps_found = 0
        for i in range(len(chunks) - 1):
            end_of_current = chunks[i].page_content[-150:]
            start_of_next = chunks[i + 1].page_content[:200]
            if end_of_current[:50] in start_of_next:
                overlaps_found += 1

        assert overlaps_found > 0, "Expected at least one overlapping chunk pair"

    def test_chunk_metadata_is_attached(self, document_processor: DocumentProcessor):
        """Every chunk must carry doc_id, filename, and chunk_index in its metadata."""
        text = "Alpha " * 500  # 3000 chars — forces 3+ chunks at chunk_size=800
        chunks = document_processor.chunk_document(
            text,
            doc_id="meta_doc",
            metadata={"filename": "report.pdf", "client_id": "client_x"},
        )

        assert chunks, "Expected at least one chunk"
        for i, chunk in enumerate(chunks):
            meta = chunk.metadata
            assert meta["doc_id"] == "meta_doc", f"Chunk {i}: missing doc_id"
            assert meta["filename"] == "report.pdf", f"Chunk {i}: missing filename"
            assert "chunk_index" in meta, f"Chunk {i}: missing chunk_index"
            assert isinstance(meta["chunk_index"], int)
            assert meta["char_count"] == len(chunk.page_content)

    def test_chunk_indices_are_sequential(self, document_processor: DocumentProcessor):
        text = "Beta gamma delta epsilon zeta. " * 200
        chunks = document_processor.chunk_document(text, "seq_doc", {"filename": "seq.pdf", "client_id": "c"})
        indices = [c.metadata["chunk_index"] for c in chunks]
        assert indices == list(range(len(chunks))), "Chunk indices must be 0-based sequential"


# ---------------------------------------------------------------------------
# Text cleaning
# ---------------------------------------------------------------------------

class TestPdfTextCleaning:
    def test_removes_page_numbers(self):
        text = "Annual Report\n\nPage 1 of 10\n\nSome content here.\n\nPage 2 of 10\n\nMore content."
        cleaned = clean_pdf_text(text)
        assert "Page 1 of 10" not in cleaned
        assert "Page 2 of 10" not in cleaned
        assert "Some content here." in cleaned

    def test_removes_repeated_header_lines(self):
        """Lines appearing 3+ times (headers/footers) should be stripped."""
        repeated_header = "CONFIDENTIAL — VERLO WEALTH MANAGEMENT"
        # Simulate header appearing on 4 pages
        text = (
            f"{repeated_header}\n\nPage content one.\n\n"
            f"{repeated_header}\n\nPage content two.\n\n"
            f"{repeated_header}\n\nPage content three.\n\n"
            f"{repeated_header}\n\nPage content four.\n\n"
        )
        cleaned = clean_pdf_text(text)
        # The header should be gone; content lines appear only once so they survive
        assert repeated_header not in cleaned
        assert "Page content one." in cleaned
        assert "Page content two." in cleaned

    def test_collapses_excessive_whitespace(self):
        text = "First paragraph.\n\n\n\n\n\nSecond paragraph."
        cleaned = clean_pdf_text(text)
        # Should not have more than 2 consecutive newlines
        assert "\n\n\n" not in cleaned

    def test_removes_bare_page_numbers(self):
        text = "Introduction text.\n\n3\n\nBody text continues here."
        cleaned = clean_pdf_text(text)
        # Bare "3" on its own line should be removed
        lines = [l.strip() for l in cleaned.split("\n")]
        assert "3" not in lines
        assert "Introduction text." in cleaned

    def test_strips_non_ascii_junk(self):
        text = "Normal text \x00\x01\x02 more normal text \xff\xfe end."
        cleaned = clean_pdf_text(text)
        for bad_char in ["\x00", "\x01", "\x02", "\xff", "\xfe"]:
            assert bad_char not in cleaned
        assert "Normal text" in cleaned
        assert "more normal text" in cleaned
