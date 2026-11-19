"""Pin retrieval to an explicitly requested historical source when safe."""

from __future__ import annotations

import re
from typing import Protocol

from app.models.retrieval import SearchResult
from app.retrieval.controlled_hybrid_retriever import ControlledRetrievalOutput
from app.retrieval.policy_status_scope import PolicyScopeDecision


_COMPARISON_PATTERN = re.compile(
    r"与当前|和当前|与现行|和现行|与新版|和新版|"
    r"当前与|当前和|现行与|现行和|新版与|新版和|"
    r"与本次|和本次|新旧|比较|对比|差异|矛盾|"
    r"版本(?:对比|比较|差异|区别|变化)|"
    r"20\d{2}年?[^。！？]{0,80}(?:和|与)20\d{2}年?"
)


class ScopeSelector(Protocol):
    def decide(
        self,
        *,
        question: str,
        upstream_allowed_document_ids: set[str] | None = None,
    ) -> PolicyScopeDecision: ...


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


def should_pin_explicit_history(
    question: str,
    decision: PolicyScopeDecision,
) -> bool:
    return bool(decision.explicitly_reincluded_source_ids) and not bool(
        _COMPARISON_PATTERN.search(question)
    )


class HistoricalReferencePinnedRetriever:
    """Avoid letting same-valued current tables displace a requested version."""

    def __init__(
        self,
        *,
        retriever: TraceableRetriever,
        policy_scope: ScopeSelector,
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

    def effective_allowed_document_ids(
        self,
        *,
        question: str,
        allowed_document_ids: set[str] | None = None,
    ) -> frozenset[str]:
        decision = self.decide(
            question=question,
            allowed_document_ids=allowed_document_ids,
        )
        if should_pin_explicit_history(question, decision):
            return frozenset(decision.explicitly_reincluded_source_ids)
        return decision.allowed_document_ids

    def retrieve(
        self,
        question: str,
        allowed_document_ids: set[str] | None = None,
    ) -> list[SearchResult]:
        effective = self.effective_allowed_document_ids(
            question=question,
            allowed_document_ids=allowed_document_ids,
        )
        return self._retriever.retrieve(
            question,
            allowed_document_ids=set(effective),
        )

    def retrieve_with_trace(
        self,
        question: str,
        allowed_document_ids: set[str] | None = None,
    ) -> ControlledRetrievalOutput:
        effective = self.effective_allowed_document_ids(
            question=question,
            allowed_document_ids=allowed_document_ids,
        )
        return self._retriever.retrieve_with_trace(
            question,
            allowed_document_ids=set(effective),
        )

