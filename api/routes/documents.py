import shutil
import tempfile
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile

from core.document_processor import DocumentProcessor
from core.vector_store import VectorStore
from models.schemas import DeleteResponse, DocumentInfo, UploadResponse
from dependencies import get_document_processor, get_vector_store

router = APIRouter(prefix="/documents", tags=["documents"])


@router.post("/upload", response_model=UploadResponse)
async def upload_document(
    file: UploadFile = File(...),
    client_id: str = Form(...),
    description: Optional[str] = Form(None),
    processor: DocumentProcessor = Depends(get_document_processor),
) -> UploadResponse:
    # Validate file type
    filename = file.filename or ""
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are accepted.")
    if file.content_type and file.content_type not in (
        "application/pdf",
        "application/octet-stream",
    ):
        raise HTTPException(status_code=400, detail="Content-Type must be application/pdf.")

    # Save to a temp file for pdfplumber
    suffix = Path(filename).suffix
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name

    try:
        result = processor.process_and_store(
            file_path=tmp_path,
            filename=filename,
            client_id=client_id,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        Path(tmp_path).unlink(missing_ok=True)

    return UploadResponse(
        **result,
        message=f"Successfully indexed {result['chunk_count']} chunks.",
    )


@router.get("", response_model=list[DocumentInfo])
async def list_documents(
    client_id: Optional[str] = None,
    store: VectorStore = Depends(get_vector_store),
) -> list[DocumentInfo]:
    docs = store.list_documents(client_id=client_id)
    return [DocumentInfo(**d) for d in docs]


@router.delete("/{doc_id}", response_model=DeleteResponse)
async def delete_document(
    doc_id: str,
    store: VectorStore = Depends(get_vector_store),
) -> DeleteResponse:
    deleted = store.delete_by_doc_id(doc_id)
    if deleted == 0:
        raise HTTPException(status_code=404, detail=f"No document found with doc_id={doc_id}")
    return DeleteResponse(doc_id=doc_id, deleted_chunks=deleted, status="deleted")
