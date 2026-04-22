"""
Singleton dependency providers for FastAPI's Depends() system.
Initialised once at startup via the lifespan handler in main.py.
"""
from __future__ import annotations

from core.document_processor import DocumentProcessor
from core.llm_chain import RAGChain
from core.retriever import AdvisorRetriever
from core.vector_store import VectorStore

# Module-level singletons — populated by the lifespan handler
_vector_store: VectorStore | None = None
_document_processor: DocumentProcessor | None = None
_rag_chain: RAGChain | None = None


def init_dependencies() -> None:
    global _vector_store, _document_processor, _rag_chain
    _vector_store = VectorStore()
    _document_processor = DocumentProcessor(_vector_store)
    retriever = AdvisorRetriever(_vector_store)
    _rag_chain = RAGChain(retriever)


def get_vector_store() -> VectorStore:
    assert _vector_store is not None, "VectorStore not initialised"
    return _vector_store


def get_document_processor() -> DocumentProcessor:
    assert _document_processor is not None, "DocumentProcessor not initialised"
    return _document_processor


def get_rag_chain() -> RAGChain:
    assert _rag_chain is not None, "RAGChain not initialised"
    return _rag_chain
