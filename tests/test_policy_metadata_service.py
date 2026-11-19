from hashlib import sha256

import pytest
from datetime import date

from app.models.document import DocumentRecord
from app.services.policy_metadata_service import (
    DocumentContentMismatchError,
    build_unavailable_metadata_record,
    validate_document_content,
    build_document_metadata_record,
)

def test_accepts_matching_document_content() -> None:
    content = b"abc"
    record = DocumentRecord(
        document_id="doc-test",
        source_filename="policy.md",
        stored_filename="doc-test.md",
        content_hash=sha256(content).hexdigest(),
        size_bytes=len(content),
    )

    result = validate_document_content(
        record=record,
        content=content,
    )

    assert result is None


def test_rejects_mismatched_document_content() -> None:
    original_content = b"abc"
    changed_content = b"abd"

    record = DocumentRecord(
        document_id="doc-test",
        source_filename="policy.md",
        stored_filename="doc-test.md",
        content_hash=sha256(original_content).hexdigest(),
        size_bytes=len(original_content),
    )

    with pytest.raises(
        DocumentContentMismatchError,
        match="文档内容与清单记录不一致",
    ):
        validate_document_content(
            record=record,
            content=changed_content,
        )


def test_builds_unavailable_metadata_record() -> None:
    record = DocumentRecord(
        document_id="doc-test",
        source_filename="policy.pdf",
        stored_filename="doc-test.pdf",
        content_hash="a" * 64,
        size_bytes=100,
    )

    result = build_unavailable_metadata_record(record)

    assert result.document_id == "doc-test"
    assert result.source_filename == "policy.pdf"
    assert result.policy_id is None
    assert result.version is None
    assert result.status is None
    assert result.effective_date is None
    assert result.metadata_source == "unavailable"


def test_pdf_metadata_is_unavailable() -> None:
    content = b"%PDF-1.4"

    record = DocumentRecord(
        document_id="doc-pdf",
        source_filename="policy.pdf",
        stored_filename="doc-pdf.pdf",
        content_hash=sha256(content).hexdigest(),
        size_bytes=len(content),
    )

    result = build_document_metadata_record(
        record=record,
        content=content,
    )

    assert result.document_id == "doc-pdf"
    assert result.policy_id is None
    assert result.status is None
    assert result.metadata_source == "unavailable"


def test_builds_metadata_from_markdown_frontmatter() -> None:
    text = """---
document_id: DOC-011
source_filename: policy.md
version: "3.0"
effective_date: "2022-08-01"
status: active
---
制度正文。
"""
    content = text.encode("utf-8")

    record = DocumentRecord(
        document_id="doc-storage",
        source_filename="policy.md",
        stored_filename="doc-storage.md",
        content_hash=sha256(content).hexdigest(),
        size_bytes=len(content),
    )

    result = build_document_metadata_record(
        record=record,
        content=content,
    )

    assert result.document_id == "doc-storage"
    assert result.policy_id == "DOC-011"
    assert result.version == "3.0"
    assert result.status == "active"
    assert result.effective_date == date(2022, 8, 1)
    assert result.metadata_source == "frontmatter"


def test_source_filename_mismatch_is_unavailable() -> None:
    text = """---
document_id: DOC-011
source_filename: other.md
version: "3.0"
effective_date: "2022-08-01"
status: active
---
制度正文。
"""
    content = text.encode("utf-8")

    record = DocumentRecord(
        document_id="doc-storage",
        source_filename="policy.md",
        stored_filename="doc-storage.md",
        content_hash=sha256(content).hexdigest(),
        size_bytes=len(content),
    )

    result = build_document_metadata_record(
        record=record,
        content=content,
    )

    assert result.metadata_source == "unavailable"
    assert result.policy_id is None
    assert result.status is None


def test_markdown_without_frontmatter_is_unavailable() -> None:
    content = "只有制度正文。".encode("utf-8")
    record = DocumentRecord(
        document_id="doc-storage",
        source_filename="policy.md",
        stored_filename="doc-storage.md",
        content_hash=sha256(content).hexdigest(),
        size_bytes=len(content),
    )

    result = build_document_metadata_record(record, content)

    assert result.document_id == "doc-storage"
    assert result.metadata_source == "unavailable"
    assert result.policy_id is None


def test_version_mismatch_is_unavailable() -> None:
    text = """---
document_id: DOC-011
source_filename: other.md
effective_date: "2022-08-01"
status: active
---
制度正文。
"""
    content = text.encode("utf-8")

    record = DocumentRecord(
        document_id="doc-storage",
        source_filename="policy.md",
        stored_filename="doc-storage.md",
        content_hash=sha256(content).hexdigest(),
        size_bytes=len(content),
    )

    result = build_document_metadata_record(
        record=record,
        content=content,
    )
    assert result.metadata_source == "unavailable"


def test_reject_mismatch_hash_record() -> None:
    original_content = b"abc"
    changed_content = b"abd"

    record = DocumentRecord(
        document_id="doc-storage",
        source_filename="policy.md",
        stored_filename="doc-storage.md",
        content_hash=sha256(original_content).hexdigest(),
        size_bytes=len(original_content),
    )
    with pytest.raises(DocumentContentMismatchError):
        build_document_metadata_record(
            record=record,
            content=changed_content,
        )
