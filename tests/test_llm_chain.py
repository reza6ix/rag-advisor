"""Tests for RAGChain — prompt structure, response shape, and chat history."""
import pytest
from unittest.mock import MagicMock, patch, PropertyMock
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from core.llm_chain import RAGChain, _extract_sources, _SYSTEM_PROMPT
from core.retriever import AdvisorRetriever
from tests.conftest import make_doc


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture()
def mock_retriever():
    retriever = MagicMock(spec=AdvisorRetriever)
    retriever.retrieve.return_value = [make_doc("Portfolio value is $425,000.", idx=0)]
    retriever.format_context.return_value = (
        "[Source: portfolio.pdf, Chunk 0]\nPortfolio value is $425,000."
    )
    return retriever


@pytest.fixture()
def rag_chain(mock_retriever):
    with patch("core.llm_chain.get_settings") as mock_settings, \
         patch("core.llm_chain.ChatGroq") as mock_groq:
        settings = MagicMock()
        settings.groq_api_key = "gsk-test-key"
        mock_settings.return_value = settings

        # Build a mock LLM that returns a realistic response object
        mock_llm = MagicMock()
        response = MagicMock(spec=AIMessage)
        response.content = "The total portfolio value for John Smith is $425,000."
        response.usage_metadata = {"input_tokens": 150, "output_tokens": 42}
        mock_llm.invoke.return_value = response
        mock_groq.return_value = mock_llm

        chain = RAGChain(mock_retriever)
        chain._llm = mock_llm
        yield chain


# ---------------------------------------------------------------------------
# Response structure
# ---------------------------------------------------------------------------

class TestAskReturnsStructuredResponse:
    def test_ask_returns_all_required_fields(self, rag_chain: RAGChain):
        context = "[Source: report.pdf, Chunk 0]\nSome financial data."
        result = rag_chain.ask("What is the portfolio value?", context)

        assert "answer" in result, "Missing 'answer' key"
        assert "model" in result, "Missing 'model' key"
        assert "input_tokens" in result, "Missing 'input_tokens' key"
        assert "output_tokens" in result, "Missing 'output_tokens' key"
        assert "sources" in result, "Missing 'sources' key"

    def test_ask_answer_is_non_empty_string(self, rag_chain: RAGChain):
        result = rag_chain.ask("question?", "context text here")
        assert isinstance(result["answer"], str)
        assert len(result["answer"]) > 0

    def test_ask_token_counts_are_integers(self, rag_chain: RAGChain):
        result = rag_chain.ask("question?", "context")
        assert isinstance(result["input_tokens"], int)
        assert isinstance(result["output_tokens"], int)

    def test_ask_sources_extracted_from_context(self, rag_chain: RAGChain):
        context = (
            "[Source: statement_q1.pdf, Chunk 0]\nData A.\n---\n"
            "[Source: annual_report.pdf, Chunk 3]\nData B."
        )
        result = rag_chain.ask("Any question?", context)
        assert "statement_q1.pdf" in result["sources"]
        assert "annual_report.pdf" in result["sources"]

    def test_ask_with_retrieval_includes_chunk_count(self, rag_chain: RAGChain):
        result = rag_chain.ask_with_retrieval("What is the portfolio value?")
        assert "retrieved_chunk_count" in result
        assert isinstance(result["retrieved_chunk_count"], int)


# ---------------------------------------------------------------------------
# Prompt / system message
# ---------------------------------------------------------------------------

class TestPromptContent:
    def test_system_prompt_contains_no_hallucinate_instruction(self):
        """The system prompt must explicitly tell the LLM not to hallucinate figures."""
        assert "do not hallucinate" in _SYSTEM_PROMPT.lower(), (
            "System prompt must contain 'do not hallucinate'"
        )

    def test_system_prompt_instructs_to_cite_sources(self):
        assert "cite" in _SYSTEM_PROMPT.lower(), (
            "System prompt must instruct Claude to cite sources"
        )

    def test_system_prompt_covers_context_only_policy(self):
        assert "context" in _SYSTEM_PROMPT.lower(), (
            "System prompt must mention answering from context only"
        )

    def test_build_prompt_returns_chat_prompt_template(self, rag_chain: RAGChain):
        from langchain_core.prompts import ChatPromptTemplate
        prompt = rag_chain.build_prompt()
        assert isinstance(prompt, ChatPromptTemplate)

    def test_prompt_template_has_context_and_question_vars(self, rag_chain: RAGChain):
        prompt = rag_chain.build_prompt()
        variables = prompt.input_variables
        assert "context" in variables
        assert "question" in variables


# ---------------------------------------------------------------------------
# Chat history
# ---------------------------------------------------------------------------

class TestChatHistory:
    def test_chat_history_is_included_in_messages(self, rag_chain: RAGChain):
        """With 2-turn chat history, the messages list should have >= 4 entries."""
        chat_history = [
            {"role": "user", "content": "What was last year's return?"},
            {"role": "assistant", "content": "Last year's return was 18.7%."},
        ]
        rag_chain.ask("What about Q1 this year?", "context", chat_history=chat_history)

        call_args = rag_chain._llm.invoke.call_args
        messages = call_args[0][0]  # first positional arg

        # system + 2 history + 1 new human = 4 minimum
        assert len(messages) >= 4, (
            f"Expected >= 4 messages with chat history, got {len(messages)}"
        )

    def test_chat_history_order_system_first(self, rag_chain: RAGChain):
        """SystemMessage must always be the first message."""
        chat_history = [
            {"role": "user", "content": "Prior question."},
            {"role": "assistant", "content": "Prior answer."},
        ]
        rag_chain.ask("New question?", "context", chat_history=chat_history)
        messages = rag_chain._llm.invoke.call_args[0][0]
        assert isinstance(messages[0], SystemMessage), "First message must be SystemMessage"

    def test_chat_history_last_message_is_human(self, rag_chain: RAGChain):
        """The last message in the list must be the current human question."""
        rag_chain.ask("Current question?", "context", chat_history=None)
        messages = rag_chain._llm.invoke.call_args[0][0]
        assert isinstance(messages[-1], HumanMessage)

    def test_chat_history_truncated_to_last_4_turns(self, rag_chain: RAGChain):
        """Only the last 4 turns of a long chat history should be sent."""
        long_history = [
            {"role": "user" if i % 2 == 0 else "assistant", "content": f"Message {i}"}
            for i in range(20)
        ]
        rag_chain.ask("Final question?", "context", chat_history=long_history)
        messages = rag_chain._llm.invoke.call_args[0][0]
        # system (1) + last 4 history (4) + current question (1) = 6
        assert len(messages) <= 6, (
            f"Chat history should be truncated to 4 turns, got {len(messages)} messages"
        )


# ---------------------------------------------------------------------------
# Source extraction helper
# ---------------------------------------------------------------------------

class TestExtractSources:
    def test_extracts_single_source(self):
        context = "[Source: report.pdf, Chunk 0]\nSome text."
        sources = _extract_sources(context)
        assert sources == ["report.pdf"]

    def test_extracts_multiple_unique_sources(self):
        context = (
            "[Source: doc_a.pdf, Chunk 0]\nText A.\n---\n"
            "[Source: doc_b.pdf, Chunk 1]\nText B.\n---\n"
            "[Source: doc_a.pdf, Chunk 2]\nText A again."
        )
        sources = _extract_sources(context)
        assert "doc_a.pdf" in sources
        assert "doc_b.pdf" in sources
        assert sources.count("doc_a.pdf") == 1, "Duplicates should be deduplicated"

    def test_returns_empty_list_for_no_sources(self):
        assert _extract_sources("Plain text with no source markers.") == []
