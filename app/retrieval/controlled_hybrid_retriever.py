"""Bounded production retriever composed from the frozen Hybrid dev strategy."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

from app.models.chunk import ChunkRecord
from app.models.retrieval import SearchResult
from app.retrieval.enumerated_list_expander import (
    add_enumerated_list_companions,
)
from app.retrieval.question_decomposer import decompose_question_with_budget
from app.retrieval.ranking_merge import append_unique_rankings
from app.retrieval.rrf import reciprocal_rank_fusion
from app.retrieval.source_neighbor_expander import pack_source_neighbors
from app.retrieval.table_companion_expander import (
    add_requested_table_companions,
)


class ScopedRetriever(Protocol):
    def retrieve(
        self,
        question: str,
        allowed_document_ids: set[str] | None = None,
    ) -> list[SearchResult]: ...


@dataclass(frozen=True, slots=True)
class ControlledRetrievalConfig:
    rrf_top_k_per_query: int = 10
    rrf_rank_constant: int = 60
    max_results_per_supplemental_query: int = 6
    max_anchors_before_packing: int = 28
    max_table_companions_per_anchor: int = 2
    max_total_table_companions: int = 10
    max_enumerated_parent_lookback: int = 3
    max_enumerated_items_per_list: int = 10
    neighbors_before: int = 1
    neighbors_after: int = 1
    max_context_packs: int = 12

    def __post_init__(self) -> None:
        positive_values = (
            self.rrf_top_k_per_query,
            self.rrf_rank_constant,
            self.max_results_per_supplemental_query,
            self.max_anchors_before_packing,
            self.max_enumerated_items_per_list,
            self.max_context_packs,
        )
        if any(value <= 0 for value in positive_values):
            raise ValueError("受控混合检索的正数配置必须大于0")
        nonnegative_values = (
            self.max_table_companions_per_anchor,
            self.max_total_table_companions,
            self.max_enumerated_parent_lookback,
            self.neighbors_before,
            self.neighbors_after,
        )
        if any(value < 0 for value in nonnegative_values):
            raise ValueError("受控混合检索的范围配置不能为负数")
        if self.max_anchors_before_packing < self.rrf_top_k_per_query:
            raise ValueError("锚点总预算不能小于原问题RRF结果数")


@dataclass(frozen=True, slots=True)
class SubqueryRetrievalTrace:
    parent_question: str
    query: str
    dense_chunk_ids: tuple[str, ...]
    bm25_chunk_ids: tuple[str, ...]
    fused_chunk_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ControlledRetrievalTrace:
    parent_question: str
    allowed_document_ids: tuple[str, ...] | None
    subqueries: tuple[SubqueryRetrievalTrace, ...]
    anchor_chunk_ids: tuple[str, ...]
    table_companion_chunk_ids: tuple[str, ...]
    enumerated_companion_chunk_ids: tuple[str, ...]
    context_pack_chunk_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ControlledRetrievalOutput:
    results: tuple[SearchResult, ...]
    trace: ControlledRetrievalTrace


def _filter_and_rerank(
    results: list[SearchResult],
    allowed_document_ids: set[str] | None,
) -> list[SearchResult]:
    selected = [
        result
        for result in results
        if (
            allowed_document_ids is None
            or result.chunk.document_id in allowed_document_ids
        )
    ]
    return [
        result.model_copy(update={"rank": rank})
        for rank, result in enumerate(selected, start=1)
    ]


class ControlledHybridRetriever:
    """Dense+BM25+RRF with bounded deterministic evidence completion."""

    def __init__(
        self,
        *,
        dense_retriever: ScopedRetriever,
        bm25_retriever: ScopedRetriever | None,
        all_chunks: list[ChunkRecord],
        config: ControlledRetrievalConfig | None = None,
        query_decomposer: Callable[[str], list[str]] = (
            decompose_question_with_budget
        ),
    ) -> None:
        chunk_ids = [chunk.chunk_id for chunk in all_chunks]
        if len(set(chunk_ids)) != len(chunk_ids):
            raise ValueError("all_chunks中的chunk_id不能重复")
        if all_chunks and bm25_retriever is None:
            raise ValueError("非空语料必须提供BM25检索器")
        self._dense_retriever = dense_retriever
        self._bm25_retriever = bm25_retriever
        self._all_chunks = list(all_chunks)
        self._config = config or ControlledRetrievalConfig()
        self._query_decomposer = query_decomposer

    def retrieve(
        self,
        question: str,
        allowed_document_ids: set[str] | None = None,
    ) -> list[SearchResult]:
        return list(
            self.retrieve_with_trace(
                question=question,
                allowed_document_ids=allowed_document_ids,
            ).results
        )

    def retrieve_with_trace(
        self,
        question: str,
        allowed_document_ids: set[str] | None = None,
    ) -> ControlledRetrievalOutput:
        queries = self._query_decomposer(question)
        allowed_tuple = (
            tuple(sorted(allowed_document_ids))
            if allowed_document_ids is not None
            else None
        )
        scoped_chunks = [
            chunk
            for chunk in self._all_chunks
            if (
                allowed_document_ids is None
                or chunk.document_id in allowed_document_ids
            )
        ]
        if not scoped_chunks or self._bm25_retriever is None:
            trace = ControlledRetrievalTrace(
                parent_question=question,
                allowed_document_ids=allowed_tuple,
                subqueries=(),
                anchor_chunk_ids=(),
                table_companion_chunk_ids=(),
                enumerated_companion_chunk_ids=(),
                context_pack_chunk_ids=(),
            )
            return ControlledRetrievalOutput(results=(), trace=trace)

        per_query_rankings: list[list[SearchResult]] = []
        subquery_traces: list[SubqueryRetrievalTrace] = []
        for query in queries:
            dense_results = _filter_and_rerank(
                self._dense_retriever.retrieve(
                    question=query,
                    allowed_document_ids=allowed_document_ids,
                ),
                allowed_document_ids,
            )
            bm25_results = _filter_and_rerank(
                self._bm25_retriever.retrieve(
                    question=query,
                    allowed_document_ids=allowed_document_ids,
                ),
                allowed_document_ids,
            )
            fused = reciprocal_rank_fusion(
                [dense_results, bm25_results],
                top_k=self._config.rrf_top_k_per_query,
                rank_constant=self._config.rrf_rank_constant,
            )
            per_query_rankings.append(fused)
            subquery_traces.append(
                SubqueryRetrievalTrace(
                    parent_question=question,
                    query=query,
                    dense_chunk_ids=tuple(
                        result.chunk.chunk_id for result in dense_results
                    ),
                    bm25_chunk_ids=tuple(
                        result.chunk.chunk_id for result in bm25_results
                    ),
                    fused_chunk_ids=tuple(
                        result.chunk.chunk_id for result in fused
                    ),
                )
            )

        anchors = append_unique_rankings(
            per_query_rankings[0],
            per_query_rankings[1:],
            max_per_supplemental_ranking=(
                self._config.max_results_per_supplemental_query
            ),
            max_total=self._config.max_anchors_before_packing,
        )
        completed_tables = add_requested_table_companions(
            question=question,
            anchors=anchors,
            all_chunks=scoped_chunks,
            max_companions_per_anchor=(
                self._config.max_table_companions_per_anchor
            ),
            max_total_companions=self._config.max_total_table_companions,
        )
        completed_lists = add_enumerated_list_companions(
            anchors=completed_tables,
            all_chunks=scoped_chunks,
            max_parent_lookback=(
                self._config.max_enumerated_parent_lookback
            ),
            max_items_per_list=(
                self._config.max_enumerated_items_per_list
            ),
        )
        packed = pack_source_neighbors(
            anchors=completed_lists,
            all_chunks=scoped_chunks,
            neighbors_before=self._config.neighbors_before,
            neighbors_after=self._config.neighbors_after,
        )[: self._config.max_context_packs]
        final_results = tuple(
            result.model_copy(update={"rank": rank})
            for rank, result in enumerate(packed, start=1)
        )
        trace = ControlledRetrievalTrace(
            parent_question=question,
            allowed_document_ids=allowed_tuple,
            subqueries=tuple(subquery_traces),
            anchor_chunk_ids=tuple(
                result.chunk.chunk_id for result in anchors
            ),
            table_companion_chunk_ids=tuple(
                result.chunk.chunk_id
                for result in completed_tables[len(anchors) :]
            ),
            enumerated_companion_chunk_ids=tuple(
                result.chunk.chunk_id
                for result in completed_lists[len(completed_tables) :]
            ),
            context_pack_chunk_ids=tuple(
                result.chunk.chunk_id for result in final_results
            ),
        )
        return ControlledRetrievalOutput(
            results=final_results,
            trace=trace,
        )
