import logging
from typing import Optional

from langchain_core.documents import Document

from core.vector_store import VectorStore

logger = logging.getLogger(__name__)

_DEDUP_THRESHOLD = 0.85  # jaccard similarity threshold for near-duplicate detection


class AdvisorRetriever:
    def __init__(self, vector_store: VectorStore):
        self._store = vector_store

    def retrieve(
        self,
        query: str,
        client_id: Optional[str] = None,
        top_k: int = 6,
    ) -> list[Document]:
        """Retrieve relevant chunks with optional client scoping and deduplication."""
        chroma_filter = {"client_id": client_id} if client_id else None

        # Fetch more than needed so deduplication doesn't shrink below top_k
        fetch_k = max(top_k * 3, 20)
        candidates = self._store.mmr_search(
            query=query,
            k=min(top_k * 2, fetch_k),
            fetch_k=fetch_k,
            filter=chroma_filter,
        )

        deduplicated = _deduplicate(candidates, threshold=_DEDUP_THRESHOLD)
        result = deduplicated[:top_k]
        logger.debug(
            "Retrieved %d chunks (after dedup from %d candidates)",
            len(result),
            len(candidates),
        )
        return result

    def format_context(self, documents: list[Document]) -> str:
        """Format chunks into the context string injected into the prompt."""
        if not documents:
            return "No relevant documents found."

        parts: list[str] = []
        for doc in documents:
            meta = doc.metadata
            filename = meta.get("filename", "unknown")
            chunk_index = meta.get("chunk_index", "?")
            header = f"[Source: {filename}, Chunk {chunk_index}]"
            parts.append(f"{header}\n{doc.page_content}")

        return "\n---\n".join(parts)


# ---------------------------------------------------------------------------
# Deduplication helpers
# ---------------------------------------------------------------------------

def _jaccard(a: str, b: str) -> float:
    """Token-level Jaccard similarity between two strings."""
    set_a = set(a.lower().split())
    set_b = set(b.lower().split())
    if not set_a or not set_b:
        return 0.0
    intersection = set_a & set_b
    union = set_a | set_b
    return len(intersection) / len(union)


def _deduplicate(docs: list[Document], threshold: float) -> list[Document]:
    """Remove documents whose content is >= threshold similar to an already-kept doc."""
    kept: list[Document] = []
    for candidate in docs:
        if all(
            _jaccard(candidate.page_content, kept_doc.page_content) < threshold
            for kept_doc in kept
        ):
            kept.append(candidate)
    return kept
