import logging
from typing import Optional

import chromadb
from chromadb.config import Settings as ChromaSettings
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document

from config import get_settings

logger = logging.getLogger(__name__)

COLLECTION_NAME = "financial_docs"


class VectorStore:
    def __init__(self, persist_dir: Optional[str] = None):
        settings = get_settings()
        self._persist_dir = persist_dir or settings.chroma_persist_dir

        self._embeddings = HuggingFaceEmbeddings(
            model_name=settings.embedding_model,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )

        self._client = chromadb.PersistentClient(
            path=self._persist_dir,
            settings=ChromaSettings(anonymized_telemetry=False),
        )

        # Ensure collection exists before wiring LangChain's Chroma wrapper
        self._client.get_or_create_collection(COLLECTION_NAME)

        self._store = Chroma(
            client=self._client,
            collection_name=COLLECTION_NAME,
            embedding_function=self._embeddings,
        )
        logger.info("VectorStore initialised (persist_dir=%s)", self._persist_dir)

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------

    def add_documents(self, documents: list[Document]) -> int:
        if not documents:
            return 0
        self._store.add_documents(documents)
        logger.info("Added %d chunks to collection", len(documents))
        return len(documents)

    # ------------------------------------------------------------------
    # Read – similarity
    # ------------------------------------------------------------------

    def similarity_search(
        self, query: str, k: int = 6, filter: Optional[dict] = None
    ) -> list[Document]:
        kwargs: dict = {"k": k}
        if filter:
            kwargs["filter"] = filter
        return self._store.similarity_search(query, **kwargs)

    def mmr_search(
        self,
        query: str,
        k: int = 6,
        fetch_k: int = 20,
        filter: Optional[dict] = None,
    ) -> list[Document]:
        kwargs: dict = {"k": k, "fetch_k": fetch_k}
        if filter:
            kwargs["filter"] = filter
        return self._store.max_marginal_relevance_search(query, **kwargs)

    # ------------------------------------------------------------------
    # Delete
    # ------------------------------------------------------------------

    def delete_by_doc_id(self, doc_id: str) -> int:
        collection = self._client.get_collection(COLLECTION_NAME)
        results = collection.get(where={"doc_id": doc_id})
        ids = results.get("ids", [])
        if ids:
            collection.delete(ids=ids)
            logger.info("Deleted %d chunks for doc_id=%s", len(ids), doc_id)
        return len(ids)

    # ------------------------------------------------------------------
    # Stats / metadata helpers
    # ------------------------------------------------------------------

    def get_collection_stats(self) -> dict:
        collection = self._client.get_collection(COLLECTION_NAME)
        results = collection.get(include=["metadatas"])
        metadatas = results.get("metadatas") or []
        unique_doc_ids = len({m.get("doc_id") for m in metadatas if m})
        return {
            "total_chunks": len(metadatas),
            "unique_doc_ids": unique_doc_ids,
            "collection_name": COLLECTION_NAME,
        }

    def list_documents(self, client_id: Optional[str] = None) -> list[dict]:
        """Return one summary dict per unique doc_id, optionally filtered by client_id."""
        collection = self._client.get_collection(COLLECTION_NAME)
        where = {"client_id": client_id} if client_id else None
        results = collection.get(where=where, include=["metadatas"])
        metadatas = results.get("metadatas") or []

        seen: dict[str, dict] = {}
        for m in metadatas:
            if not m:
                continue
            doc_id = m.get("doc_id", "")
            if doc_id not in seen:
                seen[doc_id] = {
                    "doc_id": doc_id,
                    "filename": m.get("filename", ""),
                    "client_id": m.get("client_id", ""),
                    "chunk_count": 0,
                }
            seen[doc_id]["chunk_count"] += 1

        return list(seen.values())
