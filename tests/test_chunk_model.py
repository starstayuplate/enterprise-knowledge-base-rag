import pytest
from pydantic import ValidationError

from app.models.chunk import ChunkRecord


def test_chunk_accepts_pdf_page_number() -> None:
    chunk = ChunkRecord(
        chunk_id="policy-001-chunk-000",
        document_id="policy-001",
        source_filename="制度.pdf",
        page_number=2,
        title="请假管理制度",
        text="员工连续工作满一年后可以享受年假。",
        chunk_index=0,
        token_count=10,
    )
    assert chunk.page_number == 2
    assert chunk.chunk_index == 0
    assert chunk.token_count == 10


def test_chunk_accepts_missing_page_number() -> None:
    chunk = ChunkRecord(
        chunk_id="policy-001-chunk-000",
        document_id="policy-001",
        source_filename="制度.pdf",
        page_number=None,
        title="请假管理制度",
        text="员工连续工作满一年后可以享受年假。",
        chunk_index=0,
        token_count=10,
    )
    assert chunk.page_number is None
    assert chunk.chunk_index == 0
    assert chunk.token_count == 10


def test_chunk_rejects_page_number_zero() -> None:
    with pytest.raises(ValidationError):
        ChunkRecord(
            chunk_id="policy-001-chunk-000",
            document_id="policy-001",
            source_filename="制度.pdf",
            page_number=0,
            title="请假管理制度",
            text="员工连续工作满一年后可以享受年假。",
            chunk_index=0,
            token_count=10,
        )


def test_chunk_rejects_negative_chunk_index() -> None:
    with pytest.raises(ValidationError):
        ChunkRecord(
            chunk_id="policy-001-chunk-000",
            document_id="policy-001",
            source_filename="制度.pdf",
            page_number=2,
            title="请假管理制度",
            text="员工连续工作满一年后可以享受年假。",
            chunk_index=-1,
            token_count=10,
        )


def test_chunk_rejects_token_count_zero() -> None:
    with pytest.raises(ValidationError):
        ChunkRecord(
            chunk_id="policy-001-chunk-000",
            document_id="policy-001",
            source_filename="制度.pdf",
            page_number=2,
            title="请假管理制度",
            text="员工连续工作满一年后可以享受年假。",
            chunk_index=0,
            token_count=0,
        )


def test_chunk_rejects_empty_text() -> None:
    with pytest.raises(ValidationError):
        ChunkRecord(
            chunk_id="policy-001-chunk-000",
            document_id="policy-001",
            source_filename="制度.pdf",
            page_number=2,
            title="请假管理制度",
            text="",
            chunk_index=0,
            token_count=10,
        )
