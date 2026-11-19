from dataclasses import dataclass
from typing import Protocol

from app.generation.generator import RAGGenerator
from app.models.conversation import ConversationMessage
from app.models.generation import GenerationResult
from app.retrieval.question_decomposer import (
    TooManyExplicitSubqueriesError,
    decompose_question_with_budget,
)
from app.services.query_rewriter import QueryRewriter


class Retriever(Protocol):
    def retrieve(
        self,
        question: str,
        allowed_document_ids: set[str] | None = None,
    ): ...


class QuestionGuard(Protocol):
    def evaluate(self, question: str): ...


@dataclass(frozen=True, slots=True)
class RAGAnswer:
    """RAG业务结果及本轮用于检索的独立问题。"""

    standalone_question: str
    generation_result: GenerationResult


class RAGService:
    def __init__(
        self,
        retriever: Retriever,
        generator: RAGGenerator,
        query_rewriter: QueryRewriter,
        question_guard: QuestionGuard | None = None,
    ) -> None:
        self._retriever = retriever
        self._generator = generator
        self._query_rewriter = query_rewriter
        self._question_guard = question_guard

    @staticmethod
    def _question_scope_refusal(
        error: TooManyExplicitSubqueriesError,
    ) -> GenerationResult:
        return GenerationResult(
            status="refused",
            answer=None,
            citations=[],
            detail=str(error),
        )

    async def answer(
        self,
        question: str,
        history: list[ConversationMessage],
        allowed_document_ids: set[str] | None = None,
    ) -> RAGAnswer:
        try:
            decompose_question_with_budget(question)
        except TooManyExplicitSubqueriesError as error:
            return RAGAnswer(
                standalone_question=question,
                generation_result=self._question_scope_refusal(error),
            )

        standalone_question = await self._query_rewriter.rewrite(
            question=question,
            history=history,
        )
        try:
            decompose_question_with_budget(standalone_question)
        except TooManyExplicitSubqueriesError as error:
            return RAGAnswer(
                standalone_question=standalone_question,
                generation_result=self._question_scope_refusal(error),
            )

        if self._question_guard is not None:
            guard_decision = self._question_guard.evaluate(standalone_question)
            if guard_decision is not None:
                return RAGAnswer(
                    standalone_question=standalone_question,
                    generation_result=guard_decision.to_generation_result(),
                )

        search_results = self._retriever.retrieve(
            question=standalone_question,
            allowed_document_ids=allowed_document_ids,
        )
        generation_result = await self._generator.generate(
            question=standalone_question,
            results=search_results,
        )
        return RAGAnswer(
            standalone_question=standalone_question,
            generation_result=generation_result,
        )
