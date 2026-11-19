import pytest

from app.models.chunk import ChunkRecord
from app.models.retrieval import SearchResult
from app.retrieval.rrf import (
    reciprocal_rank_fusion,
)


def make_result(
    chunk_id: str,
    rank: int,
    text: str | None = None,
) -> SearchResult:
    chunk = ChunkRecord(
        chunk_id=chunk_id,
        document_id=f"doc-{chunk_id}",
        source_filename=f"{chunk_id}.md",
        page_number=None,
        title=chunk_id,
        text=text or chunk_id,
        chunk_index=0,
        token_count=1,
    )
    return SearchResult(
        rank=rank,
        score=100.0 - rank,
        chunk=chunk,
    )


def test_fuses_rankings_and_removes_duplicates() -> None:
    dense = [
        make_result("A", 1),
        make_result("B", 2),
        make_result("C", 3),
    ]
    bm25 = [
        make_result("B", 1),
        make_result("D", 2),
        make_result("A", 3),
    ]

    fused = reciprocal_rank_fusion(
        rankings=[dense, bm25],
        top_k=4,
        rank_constant=60,
    )

    assert [
        result.chunk.chunk_id for result in fused
    ] == ["B", "A", "D", "C"]
    assert [
        result.rank for result in fused
    ] == [1, 2, 3, 4]
    assert fused[0].score == pytest.approx(
        1 / 62 + 1 / 61
    )


def test_rejects_duplicate_inside_one_ranking() -> None:
    duplicated = [
        make_result("A", 1),
        make_result("A", 2),
    ]

    with pytest.raises(
        ValueError,
        match="单组排名中chunk_id不能重复",
    ):
        reciprocal_rank_fusion(
            rankings=[duplicated, []],
            top_k=2,
        )


def test_rejects_inconsistent_chunk_metadata() -> None:
    dense = [make_result("A", 1, text="版本一")]
    bm25 = [make_result("A", 1, text="版本二")]

    with pytest.raises(
        ValueError,
        match="相同chunk_id的元数据不一致",
    ):
        reciprocal_rank_fusion(
            rankings=[dense, bm25],
            top_k=1,
        )