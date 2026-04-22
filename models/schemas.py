from pydantic import BaseModel, Field, field_validator
from typing import Optional


class UploadResponse(BaseModel):
    doc_id: str
    filename: str
    client_id: str
    chunk_count: int
    char_count: int
    status: str
    message: str


class ChatMessage(BaseModel):
    role: str = Field(..., description="Either 'user' or 'assistant'")
    content: str = Field(..., min_length=1)

    @field_validator("role")
    @classmethod
    def validate_role(cls, v: str) -> str:
        if v not in ("user", "assistant"):
            raise ValueError("role must be 'user' or 'assistant'")
        return v


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000)
    client_id: Optional[str] = None
    top_k: int = Field(default=6, ge=1, le=20)
    chat_history: Optional[list[ChatMessage]] = None


class TokenUsage(BaseModel):
    input: int
    output: int


class QueryResponse(BaseModel):
    answer: str
    sources: list[str]
    retrieved_chunks: int
    model: str
    tokens_used: TokenUsage
    latency_ms: float


class DocumentInfo(BaseModel):
    doc_id: str
    filename: str
    client_id: str
    chunk_count: int


class ChromaStats(BaseModel):
    total_chunks: int
    unique_doc_ids: int
    collection_name: str


class HealthResponse(BaseModel):
    status: str
    chroma_stats: ChromaStats
    model: str


class DeleteResponse(BaseModel):
    doc_id: str
    deleted_chunks: int
    status: str
