from app.models.retrieval import SearchResult
from app.models.chunk import ChunkRecord
from app.models.embedding import EmbeddingMetadata
from app.models.retrieval import FaissIndexMetadata, SearchResult

import pytest
from pydantic import ValidationError


chunk = ChunkRecord(
    chunk_id="DOC-002-chunk-000",
    document_id="DOC-002",
    source_filename="DOC-002_请假管理制度.md",
    page_number=None,
    title="请假管理制度",
    text="员工工作满一年后可以享受5天年假。",
    chunk_index=0,
    token_count=18,
)


def test_normal() -> None:
    result = SearchResult(
        rank=1,
        score=0.8,
        chunk=chunk,
    )

    assert result.rank == 1
    assert result.score == 0.8
    assert result.chunk.source_filename == "DOC-002_请假管理制度.md"


def test_reject_zero_rank() -> None:
    with pytest.raises(ValidationError):
        SearchResult(
            rank=0,
            score=0.8,
            chunk=chunk,
        )


def test_different_score_same_chunk() -> None:
    result1 = SearchResult(
        rank=1,
        score=0.8,
        chunk=chunk,
    )

    result2 = SearchResult(
        rank=1,
        score=0.9,
        chunk=chunk,
    )
    assert result1.score == 0.8
    assert result2.score == 0.9
    assert result1.chunk == result2.chunk == chunk


embedding = EmbeddingMetadata(
    model_name="test-model",
    dimension=2,
    max_sequence_length=512,
    normalized=True,
    dtype="float32",
)


def test_no_schema_version() -> None:
    result = FaissIndexMetadata(
        embedding=embedding,
        chunks=[chunk],
    )
    assert result.schema_version == 1
    assert result.embedding.dimension == 2
    assert result.chunks[0].chunk_id == "DOC-002-chunk-000"


def test_input_schema_version() -> None:
    with pytest.raises(ValidationError):
        FaissIndexMetadata(
            schema_version=0,
            embedding=embedding,
            chunks=[chunk],
        )


def test_input_json() -> None:
    result = FaissIndexMetadata(
        embedding=embedding,
        chunks=[chunk],
    )
    dumped = result.model_dump(mode="json")
    
    assert isinstance(dumped, dict)
    assert dumped["embedding"]["model_name"] == "test-model"
    assert dumped["chunks"][0]["chunk_id"] == "DOC-002-chunk-000"