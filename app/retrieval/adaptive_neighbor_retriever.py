"""Choose a slightly wider predecessor window only for explicit multi-part queries."""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol

from app.retrieval.controlled_hybrid_retriever import ControlledRetrievalOutput


ADAPTIVE_NEIGHBOR_VERSION = "adaptive-neighbor-v4-candidate-01"


class TraceableRetriever(Protocol):
    def retrieve(self, question: str, allowed_document_ids=None): ...

    def retrieve_with_trace(
        self, question: str, allowed_document_ids=None
    ) -> ControlledRetrievalOutput: ...


class AdaptiveNeighborRetriever:
    """Use the wide retriever only when decomposition finds a real subquestion."""

    version = ADAPTIVE_NEIGHBOR_VERSION

    def __init__(
        self,
        *,
        ordinary_retriever: TraceableRetriever,
        multi_part_retriever: TraceableRetriever,
        query_decomposer: Callable[[str], list[str]],
    ) -> None:
        self._ordinary = ordinary_retriever
        self._multi_part = multi_part_retriever
        self._query_decomposer = query_decomposer

    def _select(self, question: str) -> TraceableRetriever:
        queries = self._query_decomposer(question)
        return self._multi_part if len(queries) > 1 else self._ordinary

    def retrieve(self, question: str, allowed_document_ids=None):
        return self._select(question).retrieve(question, allowed_document_ids)

    def retrieve_with_trace(
        self, question: str, allowed_document_ids=None
    ) -> ControlledRetrievalOutput:
        return self._select(question).retrieve_with_trace(
            question,
            allowed_document_ids,
        )
