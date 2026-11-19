import pytest

from app.models.chunk import ChunkRecord
from app.retrieval.bm25_retriever import (
    BM25Retriever,
)


def make_chunk(
    index: int,
    text: str,
) -> ChunkRecord:
    return ChunkRecord(
        chunk_id=f"chunk-{index}",
        document_id=f"doc-{index}",
        source_filename=f"DOC-{index}.md",
        page_number=None,
        title=f"title-{index}",
        text=text,
        chunk_index=index,
        token_count=1,
    )


def test_returns_most_relevant_chunk_first() -> None:
    chunks = [
        make_chunk(0, "员工每年享受5天年假"),
        make_chunk(1, "广州今天天气很好"),
        make_chunk(2, "员工出差住宿上限为550元"),
    ]
    retriever = BM25Retriever(
        chunks=chunks,
        top_k=5,
    )

    results = retriever.retrieve("年假有几天")

    assert len(results) == 3
    assert results[0].chunk.chunk_id == "chunk-0"
    assert results[0].score > results[1].score
    assert [result.rank for result in results] == [
        1, 2, 3
    ]


def test_rejects_blank_question() -> None:
    retriever = BM25Retriever(
        chunks=[make_chunk(0, "年假制度")],
        top_k=1,
    )

    with pytest.raises(
        ValueError,
        match="问题分词结果不能为空",
    ):
        retriever.retrieve("   ")


def test_rejects_empty_chunks() -> None:
    with pytest.raises(
        ValueError,
        match="chunks不能为空",
    ):
        BM25Retriever(
            chunks=[],
            top_k=1,
        )


def test_rejects_non_positive_top_k() -> None:
    chunks = [make_chunk(0, "员工年假制度")]

    with pytest.raises(
        ValueError,
        match="top_k必须大于0",
    ):
        BM25Retriever(
            chunks=chunks,
            top_k=0,
        )


def test_rejects_duplicate_chunk_ids() -> None:
    chunks = [
        make_chunk(0, "员工年假制度"),
        make_chunk(0, "员工病假制度"),
    ]

    with pytest.raises(
        ValueError,
        match="chunk_id不能重复",
    ):
        BM25Retriever(
            chunks=chunks,
            top_k=1,
        )


def test_document_scope_is_applied_before_top_k() -> None:
    chunks = [
        make_chunk(0, "年假年假年假"),
        make_chunk(1, "员工年假制度"),
    ]
    retriever = BM25Retriever(chunks=chunks, top_k=1)

    results = retriever.retrieve(
        "年假",
        allowed_document_ids={"doc-1"},
    )

    assert [result.chunk.document_id for result in results] == ["doc-1"]
    assert results[0].rank == 1


def test_empty_document_scope_returns_no_bm25_results() -> None:
    retriever = BM25Retriever(
        chunks=[make_chunk(0, "员工年假制度")],
        top_k=1,
    )

    assert retriever.retrieve("年假", allowed_document_ids=set()) == []
