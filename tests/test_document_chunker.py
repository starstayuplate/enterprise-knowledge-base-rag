import pytest

from app.models.document import ParsedDocument
from app.splitters.document_chunker import chunk_document


class FakeTokenizer:
    def encode(
        self,
        text: str,
        add_special_tokens: bool,
    ) -> list[int]:
        assert add_special_tokens is False
        return [1] * len(text)


fake_tokenizer = FakeTokenizer()


def test_chunk_document_preserves_order_pages_and_token_counts() -> None:
    document1 = ParsedDocument(
        document_id="policy-001",
        source_filename="制度.pdf",
        title="测试制度",
        content_hash="a" * 64,
        page_number=1,
        text="ABCDEFGHIJKL",
    )

    document2 = ParsedDocument(
        document_id="policy-001",
        source_filename="制度.pdf",
        title="测试制度",
        content_hash="a" * 64,
        page_number=2,
        text="MNOPQR",
    )

    chunk_records = chunk_document(
        [document1, document2],
        fake_tokenizer,
        chunk_size=5,
        chunk_overlap=2,
    )

    assert [record.text for record in chunk_records] == [
        "ABCDE",
        "DEFGH",
        "GHIJK",
        "JKL",
        "MNOPQ",
        "PQR",
    ]

    assert [record.chunk_index for record in chunk_records] == [0, 1, 2, 3, 4, 5]
    assert [record.page_number for record in chunk_records] == [1, 1, 1, 1, 2, 2]
    assert [record.token_count for record in chunk_records] == [5, 5, 5, 3, 5, 3]
    assert chunk_records[-1].chunk_id == "policy-001-chunk-005"


def test_chunk_document_returns_empty_list() -> None:
    assert chunk_document([], fake_tokenizer, 5, 2) == []


def test_chunk_document_rejects_mixed_document_ids() -> None:
    document1 = ParsedDocument(
        document_id="policy-001",
        source_filename="制度.pdf",
        title="测试制度",
        content_hash="a" * 64,
        page_number=1,
        text="ABCDEFGHIJKL",
    )

    document2 = ParsedDocument(
        document_id="policy-002",
        source_filename="制度.pdf",
        title="测试制度",
        content_hash="a" * 64,
        page_number=2,
        text="MNOPQR",
    )
    with pytest.raises(ValueError):
        chunk_document(
            [document1, document2],
            fake_tokenizer,
            chunk_size=5,
            chunk_overlap=2,
        )
