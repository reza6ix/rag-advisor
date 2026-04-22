import time

from fastapi import APIRouter, Depends, HTTPException

from core.llm_chain import RAGChain
from models.schemas import QueryRequest, QueryResponse, TokenUsage
from dependencies import get_rag_chain

router = APIRouter(tags=["query"])


@router.post("/query", response_model=QueryResponse)
async def query(
    request: QueryRequest,
    chain: RAGChain = Depends(get_rag_chain),
) -> QueryResponse:
    chat_history = None
    if request.chat_history:
        chat_history = [
            {"role": msg.role, "content": msg.content}
            for msg in request.chat_history
        ]

    t_start = time.perf_counter()
    try:
        result = chain.ask_with_retrieval(
            question=request.question,
            client_id=request.client_id,
            top_k=request.top_k,
            chat_history=chat_history,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    latency_ms = (time.perf_counter() - t_start) * 1000

    return QueryResponse(
        answer=result["answer"],
        sources=result["sources"],
        retrieved_chunks=result["retrieved_chunk_count"],
        model=result["model"],
        tokens_used=TokenUsage(
            input=result["input_tokens"],
            output=result["output_tokens"],
        ),
        latency_ms=round(latency_ms, 2),
    )
