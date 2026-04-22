import hashlib
import logging
import time
from pathlib import Path

import pdfplumber
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import get_settings
from core.vector_store import VectorStore
from utils.text_cleaner import clean_pdf_text

logger = logging.getLogger(__name__)


class DocumentProcessor:
    def __init__(self, vector_store: VectorStore):
        self._store = vector_store
        settings = get_settings()
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.max_chunk_size,
            chunk_overlap=settings.chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def load_pdf(self, file_path: str) -> str:
        """Extract and clean text from a PDF file."""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"PDF not found: {file_path}")

        pages: list[str] = []
        with pdfplumber.open(file_path) as pdf:
            for page in pdf.pages:
                text = page.extract_text() or ""
                pages.append(text)

        raw_text = "\n\n".join(pages)
        cleaned = clean_pdf_text(raw_text)
        logger.info("Extracted %d chars from %s", len(cleaned), path.name)
        return cleaned

    def chunk_document(
        self, text: str, doc_id: str, metadata: dict
    ) -> list[Document]:
        """Split text into overlapping chunks and attach metadata."""
        raw_chunks = self._splitter.split_text(text)
        documents: list[Document] = []
        total_chars = len(text)

        for idx, chunk_text in enumerate(raw_chunks):
            # Rough page estimate based on character position
            char_start = text.find(chunk_text[:50]) if chunk_text else 0
            page_estimate = max(1, round((char_start / max(total_chars, 1)) * 10))

            chunk_meta = {
                **metadata,
                "doc_id": doc_id,
                "chunk_index": idx,
                "char_count": len(chunk_text),
                "page_estimate": page_estimate,
            }
            documents.append(Document(page_content=chunk_text, metadata=chunk_meta))

        logger.info(
            "Chunked doc_id=%s into %d chunks", doc_id, len(documents)
        )
        return documents

    def process_and_store(
        self, file_path: str, filename: str, client_id: str
    ) -> dict:
        """Full pipeline: load → chunk → embed → store."""
        doc_id = self.generate_doc_id(filename, client_id)

        text = self.load_pdf(file_path)
        metadata = {"filename": filename, "client_id": client_id}
        chunks = self.chunk_document(text, doc_id, metadata)

        count = self._store.add_documents(chunks)
        return {
            "doc_id": doc_id,
            "filename": filename,
            "client_id": client_id,
            "chunk_count": count,
            "char_count": len(text),
            "status": "indexed",
        }

    @staticmethod
    def generate_doc_id(filename: str, client_id: str) -> str:
        payload = f"{filename}:{client_id}:{time.time()}"
        return hashlib.md5(payload.encode()).hexdigest()
