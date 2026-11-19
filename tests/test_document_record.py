import pytest
from pydantic import ValidationError

from app.models.document import DocumentCatalog, DocumentRecord

def test_document_record_keeps_identity_and_storage_fields() -> None:
    record = DocumentRecord(
        document_id="doc-a1b2",
        source_filename="请假制度.PDF",
        stored_filename="doc-a1b2.pdf",
        content_hash="a" * 64,
        size_bytes=2048,
    )

    assert record.document_id == "doc-a1b2"
    assert record.source_filename == "请假制度.PDF"
    assert record.stored_filename == "doc-a1b2.pdf"


def test_document_record_rejects_zero_size() -> None:
    with pytest.raises(ValidationError):
        DocumentRecord(
            document_id="doc-a1b2",
            source_filename="empty.md",
            stored_filename="doc-a1b2.md",
            content_hash="a" * 64,
            size_bytes=0,
        )


def test_document_catalog_starts_empty() -> None:
    catalog = DocumentCatalog()

    assert catalog.schema_version == 1
    assert catalog.documents == []


def make_record(
    document_id: str,
    content_hash: str,
) -> DocumentRecord:
    return DocumentRecord(
        document_id=document_id,
        source_filename=f"{document_id}.md",
        stored_filename=f"{document_id}.md",
        content_hash=content_hash,
        size_bytes=4,
    )

def test_catalog_rejects_duplicate_content_hash() -> None:
    first = make_record("doc-a", "a" * 64)
    renamed_copy = make_record("doc-b", "a" * 64)

    with pytest.raises(ValidationError, match="content_hash"):
        DocumentCatalog(documents=[first, renamed_copy])


def test_catalog_rejects_duplicate_document_id() -> None:
    first = make_record("doc-a", "a" * 64)
    different_content = make_record("doc-a", "b" * 64)

    with pytest.raises(ValidationError, match="document_id"):
        DocumentCatalog(documents=[first, different_content])


def test_document_record_rejects_mismatched_stored_filename() -> None:
    with pytest.raises(
        ValidationError,
        match="stored_filename",
    ):
        DocumentRecord(
            document_id="doc-b",
            source_filename="another.md",
            stored_filename="doc-a.md",
            content_hash="b" * 64,
            size_bytes=4,
        )


def test_document_record_rejects_stored_filename_with_path() -> None:
    with pytest.raises(
        ValidationError,
        match="文档文件名不能包含路径",
    ):
        DocumentRecord(
            document_id="doc-danger",
            source_filename="policy.md",
            stored_filename=r"..\outside.md",
            content_hash="d" * 64,
            size_bytes=4,
        )
