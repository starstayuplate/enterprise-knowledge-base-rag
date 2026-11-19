import numpy as np
import pytest

from app.models.chunk import ChunkRecord
from app.retrieval.retriever import FaissRetriever
from app.stores.vector_store import build_index


class FakeEmbeddingModel:
    def __init__(self) -> None:
        self.encoded_texts: list[str] = []

    def get_embedding_dimension(self) -> int:
        return 2

    def encode(
        self,
        texts: list[str],
        **kwargs,
    ) -> np.ndarray:
        self.encoded_texts = texts
        return np.array(
            [[0.0, 1.0]],
            dtype=np.float32,
        )


def make_chunk(index: int) -> ChunkRecord:
    return ChunkRecord(
        chunk_id=f"chunk-{index}",
        document_id=f"doc-{index}",
        source_filename=f"DOC-{index}.md",
        page_number=None,
        title=f"title-{index}",
        text=f"text-{index}",
        chunk_index=index,
        token_count=1,
    )


def test_retriever_encodes_question_and_returns_top_result() -> None:
    document_vectors = np.array(
        [
            [1.0, 0.0],
            [0.0, 1.0],
        ],
        dtype=np.float32,
    )
    vector_index = build_index(vectors=document_vectors)
    chunk1 = make_chunk(0)
    chunk2 = make_chunk(1)
    chunks = [chunk1, chunk2]
    model = FakeEmbeddingModel()

    retriever = FaissRetriever(
        model,
        vector_index,
        chunks=chunks,
        top_k=1,
        )
    search_results = retriever.retrieve(question="测试问题")
    top_result = search_results[0]
    assert len(model.encoded_texts) == 1
    assert len(search_results) == 1
    assert top_result.rank == 1
    assert top_result.chunk.chunk_id == "chunk-1"
    assert top_result.score == pytest.approx(1.0)
    assert model.encoded_texts[0].endswith("测试问题")


def test_retriever_rejects_non_positive_top_k() -> None:
    document_vectors = np.array(
        [
            [1.0, 0.0],
            [0.0, 1.0],
        ],
        dtype=np.float32,
    )
    vector_index = build_index(vectors=document_vectors)
    chunk1 = make_chunk(0)
    chunk2 = make_chunk(1)
    chunks = [chunk1, chunk2]
    model = FakeEmbeddingModel()
    with pytest.raises(ValueError, match="top_k必须大于0"):
        FaissRetriever(
            model,
            vector_index,
            chunks=chunks,
            top_k=0,
        )


def test_none_document_scope_keeps_unfiltered_retrieval() -> None:
    document_vectors = np.array(
        [
            [1.0, 0.0],  # doc-0
            [0.0, 1.0],  # doc-1，与查询最相似
        ],
        dtype=np.float32,
    )
    vector_index = build_index(vectors=document_vectors)
    chunk1 = make_chunk(0)
    chunk2 = make_chunk(1)
    chunks = [chunk1, chunk2]
    model = FakeEmbeddingModel()
    retriever = FaissRetriever(
            model,
            vector_index,
            chunks=chunks,
            top_k=1,
        )
    search_results = retriever.retrieve(question="测试问题", allowed_document_ids=None)
    top_result = search_results[0]
    assert top_result.chunk.document_id == "doc-1"


def test_empty_document_scope_returns_no_results() -> None:
    document_vectors = np.array(
        [
            [1.0, 0.0],  # doc-0
            [0.0, 1.0],  # doc-1，与查询最相似
        ],
        dtype=np.float32,
    )
    vector_index = build_index(vectors=document_vectors)
    chunk1 = make_chunk(0)
    chunk2 = make_chunk(1)
    chunks = [chunk1, chunk2]
    model = FakeEmbeddingModel()
    retriever = FaissRetriever(
            model,
            vector_index,
            chunks=chunks,
            top_k=1,
        )
    search_results = retriever.retrieve(question="测试问题", allowed_document_ids=set())
    assert search_results == []
    assert model.encoded_texts == []


def test_document_scope_returns_best_allowed_result() -> None:
    document_vectors = np.array(
        [
            [1.0, 0.0],  # doc-0
            [0.0, 1.0],  # doc-1，与查询最相似
        ],
        dtype=np.float32,
    )
    vector_index = build_index(vectors=document_vectors)
    chunk1 = make_chunk(0)
    chunk2 = make_chunk(1)
    chunks = [chunk1, chunk2]
    model = FakeEmbeddingModel()
    retriever = FaissRetriever(
            model,
            vector_index,
            chunks=chunks,
            top_k=1,
        )
    search_results = retriever.retrieve(question="测试问题", allowed_document_ids={"doc-0"})
    top_result = search_results[0]
    assert len(search_results) == 1
    assert top_result.rank == 1
    assert top_result.chunk.document_id == "doc-0"
