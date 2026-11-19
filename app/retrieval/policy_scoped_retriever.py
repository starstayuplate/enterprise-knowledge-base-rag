"""Apply a query-aware document scope before every retrieval stage."""

from __future__ import annotations

from typing import Protocol

from app.models.retrieval import SearchResult
from app.retrieval.controlled_hybrid_retriever import ControlledRetrievalOutput
from app.retrieval.policy_status_scope import PolicyScopeDecision, PolicyStatusScope


class TraceableRetriever(Protocol):
    def retrieve(
        self,
        question: str,
        allowed_document_ids: set[str] | None = None,
    ) -> list[SearchResult]: ...

    def retrieve_with_trace(
        self,
        question: str,
        allowed_document_ids: set[str] | None = None,
    ) -> ControlledRetrievalOutput: ...


class PolicyScopedRetriever:
    """Intersect caller scope with policy status before delegated retrieval."""

    def __init__(
        self,
        *,
        retriever: TraceableRetriever,
        policy_scope: PolicyStatusScope,
    ) -> None:
        self._retriever = retriever
        self._policy_scope = policy_scope

    def decide(
        self,
        *,
        question: str,
        allowed_document_ids: set[str] | None = None,
    ) -> PolicyScopeDecision:
        return self._policy_scope.decide(
            question=question,
            upstream_allowed_document_ids=allowed_document_ids,
        )

    def retrieve(
        self,
        question: str,
        allowed_document_ids: set[str] | None = None,
    ) -> list[SearchResult]:
        decision = self.decide(
            question=question,
            allowed_document_ids=allowed_document_ids,
        )
        return self._retriever.retrieve(
            question,
            allowed_document_ids=set(decision.allowed_document_ids),
        )

    def retrieve_with_trace(
        self,
        question: str,
        allowed_document_ids: set[str] | None = None,
    ) -> ControlledRetrievalOutput:
        decision = self.decide(
            question=question,
            allowed_document_ids=allowed_document_ids,
        )
        return self._retriever.retrieve_with_trace(
            question,
            allowed_document_ids=set(decision.allowed_document_ids),
        )
