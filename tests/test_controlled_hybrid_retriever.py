import pytest

from app.models.chunk import ChunkRecord
from app.models.retrieval import SearchResult
from app.retrieval.controlled_hybrid_retriever import (
    ControlledHybridRetriever,
    ControlledRetrievalConfig,
)
from app.retrieval.question_decomposer import TooManyExplicitSubqueriesError


def make_chunk(
    chunk_id: str,
    *,
    document_id: str | None = None,
    chunk_index: int = 0,
    text: str | None = None,
    heading_path: list[str] | None = None,
) -> ChunkRecord:
    resolved_document_id = document_id or f"doc-{chunk_id}"
    return ChunkRecord(
        chunk_id=chunk_id,
        document_id=resolved_document_id,
        source_filename=f"{resolved_document_id}.md",
        page_number=None,
        title="制度",
        text=text or f"正文{chunk_id}",
        chunk_index=chunk_index,
        token_count=1,
        source_block_ids=[f"B-{chunk_id}"],
        heading_path=heading_path or ["制度表"],
        chunk_strategy="structured-v1",
    )


def make_results(chunks: list[ChunkRecord]) -> list[SearchResult]:
    return [
        SearchResult(rank=rank, score=1.0 / rank, chunk=chunk)
        for rank, chunk in enumerate(chunks, start=1)
    ]


class FakeScopedRetriever:
    def __init__(
        self,
        rankings: dict[str, list[SearchResult]],
        default: list[SearchResult] | None = None,
    ) -> None:
        self.rankings = rankings
        self.default = default or []
        self.calls: list[tuple[str, set[str] | None]] = []

    def retrieve(
        self,
        question: str,
        allowed_document_ids: set[str] | None = None,
    ) -> list[SearchResult]:
        self.calls.append((question, allowed_document_ids))
        return list(self.rankings.get(question, self.default))


def make_hybrid(
    chunks: list[ChunkRecord],
    rankings: dict[str, list[SearchResult]],
    *,
    config: ControlledRetrievalConfig | None = None,
) -> tuple[
    ControlledHybridRetriever,
    FakeScopedRetriever,
    FakeScopedRetriever,
]:
    dense = FakeScopedRetriever(rankings)
    bm25 = FakeScopedRetriever(rankings)
    hybrid = ControlledHybridRetriever(
        dense_retriever=dense,
        bm25_retriever=bm25,
        all_chunks=chunks,
        config=config,
    )
    return hybrid, dense, bm25


def test_trace_links_every_explicit_subquery_to_parent_question() -> None:
    question = "住宿限额是多少？谁负责审批？"
    chunks = [make_chunk(name) for name in ("A", "B", "C")]
    rankings = {
        question.rstrip("？"): make_results([chunks[0]]),
        "住宿限额是多少": make_results([chunks[1]]),
        "谁负责审批": make_results([chunks[2]]),
    }
    hybrid, _, _ = make_hybrid(chunks, rankings)

    output = hybrid.retrieve_with_trace(question)

    assert [item.query for item in output.trace.subqueries] == [
        question.rstrip("？"),
        "住宿限额是多少",
        "谁负责审批",
    ]
    assert all(
        item.parent_question == question
        for item in output.trace.subqueries
    )
    assert set(output.trace.anchor_chunk_ids) == {"A", "B", "C"}


def test_scope_filter_blocks_candidate_and_neighbor_leakage() -> None:
    allowed = make_chunk("allowed", document_id="doc-allowed")
    blocked = make_chunk("blocked", document_id="doc-blocked")
    rankings = {
        "年假需要什么材料": make_results([blocked, allowed]),
    }
    hybrid, dense, bm25 = make_hybrid([allowed, blocked], rankings)

    output = hybrid.retrieve_with_trace(
        "年假需要什么材料？",
        allowed_document_ids={"doc-allowed"},
    )

    assert output.results
    assert all(
        result.chunk.document_id == "doc-allowed"
        for result in output.results
    )
    assert output.trace.allowed_document_ids == ("doc-allowed",)
    assert dense.calls[0][1] == {"doc-allowed"}
    assert bm25.calls[0][1] == {"doc-allowed"}


def test_empty_scope_does_not_call_child_retrievers() -> None:
    chunk = make_chunk("A")
    hybrid, dense, bm25 = make_hybrid(
        [chunk],
        {"年假是多少": make_results([chunk])},
    )

    output = hybrid.retrieve_with_trace(
        "年假是多少？",
        allowed_document_ids=set(),
    )

    assert output.results == ()
    assert output.trace.allowed_document_ids == ()
    assert dense.calls == []
    assert bm25.calls == []


def test_requested_table_companion_is_added_before_neighbor_packing() -> None:
    competitive = make_chunk(
        "competitive",
        document_id="doc-table",
        chunk_index=0,
        text=(
            "分类：使用竞争性科研经费 | "
            "人员岗位职级：其他人员 | 高铁：一等座"
        ),
    )
    other = make_chunk(
        "other",
        document_id="doc-table",
        chunk_index=1,
        text=(
            "分类：使用其他经费 | "
            "人员岗位职级：其他人员 | 高铁：二等座"
        ),
    )
    question = "使用竞争性科研经费和使用其他经费分别可坐什么席别？"
    hybrid, _, _ = make_hybrid(
        [competitive, other],
        {question.rstrip("？"): make_results([competitive])},
    )

    output = hybrid.retrieve_with_trace(question)

    assert output.trace.table_companion_chunk_ids == ("other",)
    assert len(output.results) == 1
    assert "高铁：一等座" in output.results[0].chunk.text
    assert "高铁：二等座" in output.results[0].chunk.text


def test_final_context_is_capped_at_twelve_packs() -> None:
    primary = [make_chunk(f"P{index:02d}") for index in range(10)]
    supplemental = [make_chunk(f"S{index:02d}") for index in range(6)]
    chunks = [*primary, *supplemental]
    question = "住宿限额是多少？谁负责审批？"
    rankings = {
        question.rstrip("？"): make_results(primary),
        "住宿限额是多少": make_results(supplemental),
        "谁负责审批": [],
    }
    hybrid, _, _ = make_hybrid(chunks, rankings)

    output = hybrid.retrieve_with_trace(question)

    assert len(output.trace.anchor_chunk_ids) == 16
    assert len(output.results) == 12
    assert [result.rank for result in output.results] == list(range(1, 13))


def test_more_than_eighteen_explicit_parts_is_rejected() -> None:
    chunk = make_chunk("A")
    hybrid, _, _ = make_hybrid([chunk], {})
    question = "".join(
        f"第{index}项需要什么材料？"
        for index in range(1, 20)
    )

    with pytest.raises(TooManyExplicitSubqueriesError):
        hybrid.retrieve(question)


def test_config_rejects_anchor_budget_smaller_than_primary_rrf() -> None:
    with pytest.raises(ValueError, match="锚点总预算"):
        ControlledRetrievalConfig(
            rrf_top_k_per_query=10,
            max_anchors_before_packing=9,
        )
