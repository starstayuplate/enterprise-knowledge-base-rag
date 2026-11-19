from app.models.conversation import ConversationMessage
from app.models.generation import GenerationResult
from app.services.rag_service import RAGService


def _run_immediate(coroutine):
    """Resolve fake-only coroutines without creating a Windows event loop."""
    try:
        coroutine.send(None)
    except StopIteration as completed:
        return completed.value
    finally:
        coroutine.close()
    raise AssertionError("测试协程不应挂起到真实异步I/O")


class FakeRetriever:
    def __init__(self) -> None:
        self.received_question: str | None = None
        self.received_allowed_document_ids: set[str] | None = None
        self.results = []

    def retrieve(
        self,
        question: str,
        allowed_document_ids: set[str] | None = None,
    ):
        self.received_question = question
        self.received_allowed_document_ids = allowed_document_ids
        return self.results


class FakeGenerator:
    def __init__(self) -> None:
        self.received_question: str | None = None
        self.received_results = None

    async def generate(self, question: str, results):
        self.received_question = question
        self.received_results = results

        return GenerationResult(
            status="refused",
            answer=None,
            citations=[],
            detail="根据现有资料无法回答该问题。",
        )


def test_rag_service_retrieves_then_generates() -> None:
    retriever = FakeRetriever()
    generator = FakeGenerator()
    query_rewriter = FakeQueryRewriter("测试问题")
    service = RAGService(
        retriever=retriever,
        generator=generator,
        query_rewriter=query_rewriter,
    )
    rag_answer = _run_immediate(
        service.answer(
            question="测试问题",
            history=[],
        )
    )

    assert rag_answer.generation_result.status == "refused"
    assert rag_answer.standalone_question == "测试问题"
    assert retriever.received_question == "测试问题"
    assert generator.received_question == "测试问题"
    assert generator.received_results is retriever.results


class FakeQueryRewriter:
    def __init__(self, rewritten_question: str) -> None:
        self.received_question: str | None = None
        self.received_history = None
        self.rewritten_question = rewritten_question

    async def rewrite(self, question: str, history):
        self.received_question = question
        self.received_history = history
        return self.rewritten_question


class FakeGuardDecision:
    def to_generation_result(self) -> GenerationResult:
        return GenerationResult(
            status="refused",
            answer=None,
            citations=[],
            detail="请补充经费类别。",
        )


class FakeQuestionGuard:
    def __init__(self, blocked_question: str | None = None) -> None:
        self.blocked_question = blocked_question
        self.received_question: str | None = None

    def evaluate(self, question: str):
        self.received_question = question
        if question == self.blocked_question:
            return FakeGuardDecision()
        return None


def test_rag_service_rewrites_before_retrieval() -> None:
    history_question = "员工每年可以享受多少天年假？"
    history_answer = "员工每年可以享受5天年假。"
    history = [
        ConversationMessage(role="user", content=history_question),
        ConversationMessage(role="assistant", content=history_answer),
    ]
    question = "那需要谁批准？"
    standalone_question = "年假申请需要谁批准？"
    rewriter = FakeQueryRewriter(standalone_question)

    retriever = FakeRetriever()
    generator = FakeGenerator()

    service = RAGService(
        retriever=retriever,
        generator=generator,
        query_rewriter=rewriter,
    )

    rag_answer = _run_immediate(
        service.answer(
            question=question,
            history=history,
        )
    )

    assert rewriter.received_question == question
    assert rewriter.received_history == history
    assert rag_answer.generation_result.status == "refused"
    assert rag_answer.standalone_question == standalone_question


def test_rag_service_forwards_document_scope_to_retriever() -> None:
    standalone_question = "年假申请需要谁批准？"
    rewriter = FakeQueryRewriter(standalone_question)
    retriever = FakeRetriever()
    generator = FakeGenerator()
    service = RAGService(
        retriever=retriever,
        generator=generator,
        query_rewriter=rewriter,
    )
    _run_immediate(
        service.answer(
            question="当前住宿上限是多少？",
            history=[],
            allowed_document_ids={"doc-active"},
        )
    )
    assert retriever.received_allowed_document_ids == {
        "doc-active"
    }


def test_rag_service_returns_clarification_before_rewrite_when_question_is_too_broad() -> None:
    question = "".join(
        f"第{index}项需要什么材料？"
        for index in range(1, 20)
    )
    rewriter = FakeQueryRewriter("不应执行改写")
    retriever = FakeRetriever()
    generator = FakeGenerator()
    service = RAGService(
        retriever=retriever,
        generator=generator,
        query_rewriter=rewriter,
    )

    rag_answer = _run_immediate(
        service.answer(question=question, history=[])
    )

    result = rag_answer.generation_result
    assert result.status == "refused"
    assert result.answer is None
    assert result.citations == []
    assert "包含19个独立问点" in result.detail
    assert "请拆分为多个问题后重新提问" in result.detail
    assert rag_answer.standalone_question == question
    assert rewriter.received_question is None
    assert retriever.received_question is None
    assert generator.received_question is None


def test_rag_service_returns_clarification_when_rewrite_becomes_too_broad() -> None:
    rewritten_question = "".join(
        f"第{index}项需要什么材料？"
        for index in range(1, 20)
    )
    rewriter = FakeQueryRewriter(rewritten_question)
    retriever = FakeRetriever()
    generator = FakeGenerator()
    service = RAGService(
        retriever=retriever,
        generator=generator,
        query_rewriter=rewriter,
    )

    rag_answer = _run_immediate(
        service.answer(question="请继续说明。", history=[])
    )

    result = rag_answer.generation_result
    assert result.status == "refused"
    assert "包含19个独立问点" in result.detail
    assert rag_answer.standalone_question == rewritten_question
    assert rewriter.received_question == "请继续说明。"
    assert retriever.received_question is None
    assert generator.received_question is None


def test_question_guard_runs_after_history_rewrite_and_before_retrieval() -> None:
    rewritten_question = "其他人员去武汉住宿费是多少？"
    rewriter = FakeQueryRewriter(rewritten_question)
    retriever = FakeRetriever()
    generator = FakeGenerator()
    guard = FakeQuestionGuard(blocked_question=rewritten_question)
    service = RAGService(
        retriever=retriever,
        generator=generator,
        query_rewriter=rewriter,
        question_guard=guard,
    )

    result = _run_immediate(
        service.answer(
            question="那武汉呢？",
            history=[ConversationMessage(role="user", content="住宿费是多少？")],
        )
    )

    assert guard.received_question == rewritten_question
    assert result.standalone_question == rewritten_question
    assert result.generation_result.status == "refused"
    assert result.generation_result.detail == "请补充经费类别。"
    assert retriever.received_question is None
    assert generator.received_question is None


def test_question_guard_allows_complete_rewrite_to_continue() -> None:
    rewritten_question = "其他人员使用竞争性科研经费去武汉住宿费是多少？"
    rewriter = FakeQueryRewriter(rewritten_question)
    retriever = FakeRetriever()
    generator = FakeGenerator()
    guard = FakeQuestionGuard(blocked_question=None)
    service = RAGService(
        retriever=retriever,
        generator=generator,
        query_rewriter=rewriter,
        question_guard=guard,
    )

    _run_immediate(
        service.answer(
            question="那武汉呢？",
            history=[ConversationMessage(role="user", content="其他人员使用竞争性科研经费的住宿费是多少？")],
        )
    )

    assert guard.received_question == rewritten_question
    assert retriever.received_question == rewritten_question
    assert generator.received_question == rewritten_question
