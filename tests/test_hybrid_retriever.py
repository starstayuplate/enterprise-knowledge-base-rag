import pytest

from app.models.chunk import ChunkRecord
from app.models.retrieval import SearchResult
from app.retrieval.hybrid_retriever import (
    HybridRetriever,
)


def make_result(
    chunk_id: str,
    rank: int,
) -> SearchResult:
    chunk = ChunkRecord(
        chunk_id=chunk_id,
        document_id=f"doc-{chunk_id}",
        source_filename=f"{chunk_id}.md",
        page_number=None,
        title=chunk_id,
        text=chunk_id,
        chunk_index=0,
        token_count=1,
    )
    return SearchResult(
        rank=rank,
        score=1.0 / rank,
        chunk=chunk,
    )


class FakeRetriever:
    def __init__(
        self,
        results: list[SearchResult],
    ) -> None:
        self.results = results
        self.questions: list[str] = []

    def retrieve(
        self,
        question: str,
    ) -> list[SearchResult]:
        self.questions.append(question)
        return self.results


def test_calls_both_retrievers_and_fuses() -> None:
    dense = FakeRetriever([
        make_result("A", 1),
        make_result("B", 2),
        make_result("C", 3),
    ])
    bm25 = FakeRetriever([
        make_result("B", 1),
        make_result("D", 2),
        make_result("A", 3),
    ])
    hybrid = HybridRetriever(
        dense_retriever=dense,
        bm25_retriever=bm25,
        top_k=4,
    )

    results = hybrid.retrieve("测试问题")
    chunk_ids = [
        result.chunk.chunk_id
        for result in results
    ]

    assert dense.questions == ["测试问题"]
    assert bm25.questions == ["测试问题"]
    assert chunk_ids == ["B", "A", "D", "C"]
    assert len(chunk_ids) == len(set(chunk_ids))


def test_rejects_non_positive_top_k() -> None:
    empty = FakeRetriever([])

    with pytest.raises(
        ValueError,
        match="top_k必须大于0",
    ):
        HybridRetriever(
            dense_retriever=empty,
            bm25_retriever=empty,
            top_k=0,
        )


def test_rejects_non_positive_rank_constant() -> None:
    empty = FakeRetriever([])

    with pytest.raises(
        ValueError,
        match="rank_constant必须大于0",
    ):
        HybridRetriever(
            dense_retriever=empty,
            bm25_retriever=empty,
            top_k=5,
            rank_constant=0,
        )
