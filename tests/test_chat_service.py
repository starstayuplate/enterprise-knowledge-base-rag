import asyncio

import pytest

from app.main import ChatService
from app.models.conversation import ConversationMessage
from app.models.generation import GenerationResult
from app.services.session_store import InMemorySessionStore
from app.services.rag_service import RAGAnswer


class FakeRAGService:
    def __init__(self) -> None:
        self.received_question: str | None = None
        self.received_history = None
        self.received_allowed_document_ids: (
            set[str] | None
        ) = None
        self.standalone_question = "已经消歧的当前问题"

    async def answer(
        self,
        question: str,
        history: list[ConversationMessage],
        allowed_document_ids: set[str] | None = None,
    ) -> RAGAnswer:
        self.received_question = question
        self.received_history = history
        self.received_allowed_document_ids = (
            allowed_document_ids
        )

        return RAGAnswer(
            standalone_question=self.standalone_question,
            generation_result=GenerationResult(
                status="refused",
                answer=None,
                citations=[],
                detail="根据现有资料无法回答该问题。",
            ),
        )


def test_chat_service_delegates_to_rag_service() -> None:
    fake_rag_service = FakeRAGService()
    session_store = InMemorySessionStore(max_turns=2)
    session_id = "session-A"
    user_content = "员工每年可以享受多少天年假？"
    assistant_content = "员工每年可以享受5天年假。"
    session_store.add_turn(
        session_id=session_id,
        user_content=user_content,
        assistant_content=assistant_content,
    )
    expected_history = session_store.get_history(session_id)

    service = ChatService(
        service=fake_rag_service,
        session_store=session_store,
    )
    question = "当前问题"
    result = asyncio.run(
        service.reply(
            session_id=session_id,
            question=question,
            allowed_document_ids={"doc-active"},
        )
    )

    assert result.status == "refused"
    assert fake_rag_service.received_question == question
    assert fake_rag_service.received_history == expected_history

    saved_history = session_store.get_history(session_id)
    assert saved_history[-2].role == "user"
    assert saved_history[-2].content == (
        fake_rag_service.standalone_question
    )
    assert saved_history[-1].role == "assistant"
    assert saved_history[-1].content == result.detail
    assert fake_rag_service.received_allowed_document_ids == {
        "doc-active"
    }


class FailingRAGService:
    async def answer(
        self,
        question: str,
        history: list[ConversationMessage],
        allowed_document_ids: set[str] | None = None,
    ) -> GenerationResult:
        raise RuntimeError("模拟RAG服务失败")


def test_chat_service_does_not_save_incomplete_turn() -> None:
    fake_rag_service = FailingRAGService()
    session_store = InMemorySessionStore(max_turns=2)
    session_id = "session-B"

    user_content = "员工每年可以享受多少天年假？"
    assistant_content = "员工每年可以享受5天年假。"
    session_store.add_turn(
        session_id=session_id,
        user_content=user_content,
        assistant_content=assistant_content,
    )
    expected_history = session_store.get_history(session_id)

    service = ChatService(
        service=fake_rag_service,
        session_store=session_store,
    )
    question = "当前问题"
    with pytest.raises(RuntimeError, match="模拟RAG服务失败"):
        asyncio.run(
            service.reply(
                session_id=session_id,
                question=question,
            )
        )

    assert session_store.get_history(session_id) == expected_history


def test_chat_service_refuses_before_model_when_no_document_is_queryable() -> None:
    fake_rag_service = FakeRAGService()
    session_store = InMemorySessionStore(max_turns=2)
    service = ChatService(
        service=fake_rag_service,
        session_store=session_store,
        default_allowed_document_ids=set(),
    )

    result = asyncio.run(
        service.reply(
            session_id="session-disabled-only",
            question="当前差旅制度的住宿标准是多少？",
        )
    )

    assert result.status == "refused"
    assert result.citations == []
    assert "停用文档不会参与检索" in result.detail
    assert fake_rag_service.received_question is None
    history = session_store.get_history("session-disabled-only")
    assert history[-2].content == "当前差旅制度的住宿标准是多少？"
    assert history[-1].content == result.detail


def test_chat_service_intersects_requested_scope_with_queryable_scope() -> None:
    fake_rag_service = FakeRAGService()
    service = ChatService(
        service=fake_rag_service,
        session_store=InMemorySessionStore(max_turns=2),
        default_allowed_document_ids={"doc-active", "doc-pdf"},
    )

    asyncio.run(
        service.reply(
            session_id="session-scoped",
            question="当前制度是什么？",
            allowed_document_ids={"doc-active", "doc-disabled"},
        )
    )

    assert fake_rag_service.received_allowed_document_ids == {"doc-active"}
