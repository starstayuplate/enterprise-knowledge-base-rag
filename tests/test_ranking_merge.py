from app.models.chunk import ChunkRecord
from app.models.retrieval import SearchResult
from app.retrieval.ranking_merge import append_unique_rankings, round_robin_rankings


def _result(chunk_id: str, rank: int) -> SearchResult:
    return SearchResult(
        rank=rank,
        score=1 / rank,
        chunk=ChunkRecord(
            chunk_id=chunk_id,
            document_id="DOC",
            source_filename="DOC.md",
            page_number=None,
            title="DOC",
            text=chunk_id,
            chunk_index=rank,
            token_count=1,
        ),
    )


def test_round_robin_preserves_each_subquery_and_deduplicates() -> None:
    merged = round_robin_rankings(
        [
            [_result("A", 1), _result("B", 2), _result("C", 3)],
            [_result("D", 1), _result("A", 2), _result("E", 3)],
        ],
        top_k=4,
    )

    assert [result.chunk.chunk_id for result in merged] == ["A", "D", "B", "C"]
    assert [result.rank for result in merged] == [1, 2, 3, 4]


def test_append_unique_keeps_primary_before_bounded_supplements() -> None:
    merged = append_unique_rankings(
        [_result("A", 1), _result("B", 2)],
        [
            [_result("A", 1), _result("C", 2), _result("E", 3)],
            [_result("D", 1), _result("F", 2), _result("G", 3)],
        ],
        max_per_supplemental_ranking=2,
        max_total=5,
    )

    assert [result.chunk.chunk_id for result in merged] == ["A", "B", "D", "C", "F"]
    assert [result.rank for result in merged] == [1, 2, 3, 4, 5]


def test_append_unique_shares_fixed_budget_across_five_subqueries() -> None:
    primary = [_result(f"P{index}", index) for index in range(1, 11)]
    supplemental = [
        [_result(f"S{query_index}-{rank}", rank) for rank in range(1, 7)]
        for query_index in range(1, 6)
    ]

    merged = append_unique_rankings(
        primary,
        supplemental,
        max_per_supplemental_ranking=6,
        max_total=28,
    )

    chunk_ids = [result.chunk.chunk_id for result in merged]
    assert chunk_ids[:10] == [f"P{index}" for index in range(1, 11)]
    assert len(chunk_ids) == 28
    assert all(
        any(chunk_id.startswith(f"S{query_index}-") for chunk_id in chunk_ids)
        for query_index in range(1, 6)
    )
    assert chunk_ids[10:15] == [f"S{query_index}-1" for query_index in range(1, 6)]
