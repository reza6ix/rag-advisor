import logging
import re
from typing import Optional

from langchain_groq import ChatGroq
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate

from config import get_settings
from core.retriever import AdvisorRetriever

logger = logging.getLogger(__name__)

_MODEL = "llama-3.3-70b-versatile"
_SYSTEM_PROMPT = (
    "You are an expert financial advisor assistant. "
    "Answer questions based strictly on the provided document context. "
    "If the answer is not in the context, say so clearly — do not guess. "
    "Do not hallucinate financial figures, account numbers, or portfolio data. "
    "Always cite which document/source your answer comes from by referencing "
    "the [Source: ...] tags present in the context."
)


class RAGChain:
    def __init__(self, retriever: AdvisorRetriever):
        self._retriever = retriever
        settings = get_settings()
        self._llm = ChatGroq(
            model=_MODEL,
            temperature=0.1,
            max_tokens=2048,
            api_key=settings.groq_api_key,
        )
        self._prompt = self.build_prompt()
        logger.info("RAGChain initialised with model=%s", _MODEL)

    # ------------------------------------------------------------------
    # Prompt
    # ------------------------------------------------------------------

    def build_prompt(self) -> ChatPromptTemplate:
        return ChatPromptTemplate.from_messages(
            [
                ("system", _SYSTEM_PROMPT),
                (
                    "human",
                    "Context from financial documents:\n\n{context}\n\n"
                    "Question: {question}",
                ),
            ]
        )

    # ------------------------------------------------------------------
    # Core ask
    # ------------------------------------------------------------------

    def ask(
        self,
        question: str,
        context: str,
        chat_history: Optional[list[dict]] = None,
    ) -> dict:
        """Call Groq LLM with context and optional conversational history."""
        messages: list = [SystemMessage(content=_SYSTEM_PROMPT)]

        # Prepend last 4 turns (8 messages max) of chat history
        if chat_history:
            for turn in chat_history[-4:]:
                role = turn.get("role", "user")
                content = turn.get("content", "")
                if role == "user":
                    messages.append(HumanMessage(content=content))
                else:
                    messages.append(AIMessage(content=content))

        human_text = (
            f"Context from financial documents:\n\n{context}\n\nQuestion: {question}"
        )
        messages.append(HumanMessage(content=human_text))

        response = self._llm.invoke(messages)

        input_tokens = 0
        output_tokens = 0
        usage = getattr(response, "usage_metadata", None)
        if usage:
            input_tokens = usage.get("input_tokens", 0)
            output_tokens = usage.get("output_tokens", 0)

        sources = _extract_sources(context)
        return {
            "answer": response.content,
            "model": _MODEL,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "sources": sources,
        }

    # ------------------------------------------------------------------
    # Full pipeline
    # ------------------------------------------------------------------

    def ask_with_retrieval(
        self,
        question: str,
        client_id: Optional[str] = None,
        top_k: int = 6,
        chat_history: Optional[list[dict]] = None,
    ) -> dict:
        """End-to-end: retrieve → format context → ask Groq LLM."""
        docs = self._retriever.retrieve(question, client_id=client_id, top_k=top_k)
        context = self._retriever.format_context(docs)
        result = self.ask(question, context, chat_history=chat_history)
        result["retrieved_chunk_count"] = len(docs)
        return result


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _extract_sources(context: str) -> list[str]:
    """Pull unique filenames from [Source: filename, Chunk N] markers."""
    matches = re.findall(r"\[Source:\s*([^,\]]+)", context)
    seen: dict[str, None] = {}
    for m in matches:
        seen[m.strip()] = None
    return list(seen.keys())
