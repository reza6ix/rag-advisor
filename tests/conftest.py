"""Shared pytest fixtures."""
import sys
import os

# Ensure the project root is on the path so imports work without installation
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import tempfile
import pytest
from unittest.mock import MagicMock, patch
from langchain_core.documents import Document

from core.vector_store import VectorStore
from core.document_processor import DocumentProcessor
from core.retriever import AdvisorRetriever


@pytest.fixture()
def tmp_chroma_dir():
    with tempfile.TemporaryDirectory() as d:
        yield d


@pytest.fixture()
def vector_store(tmp_chroma_dir):
    """Real VectorStore backed by a temp ChromaDB directory."""
    with patch("core.vector_store.get_settings") as mock_settings:
        settings = MagicMock()
        settings.chroma_persist_dir = tmp_chroma_dir
        settings.embedding_model = "all-MiniLM-L6-v2"
        mock_settings.return_value = settings
        store = VectorStore(persist_dir=tmp_chroma_dir)
        yield store


@pytest.fixture()
def document_processor(vector_store):
    with patch("core.document_processor.get_settings") as mock_settings:
        settings = MagicMock()
        settings.max_chunk_size = 800
        settings.chunk_overlap = 150
        mock_settings.return_value = settings
        yield DocumentProcessor(vector_store)


@pytest.fixture()
def retriever(vector_store):
    return AdvisorRetriever(vector_store)


def make_doc(content: str, doc_id: str = "doc1", client_id: str = "client_a", idx: int = 0) -> Document:
    return Document(
        page_content=content,
        metadata={
            "doc_id": doc_id,
            "filename": f"{doc_id}.pdf",
            "client_id": client_id,
            "chunk_index": idx,
            "char_count": len(content),
            "page_estimate": 1,
        },
    )
