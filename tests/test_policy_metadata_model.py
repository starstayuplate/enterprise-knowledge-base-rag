from datetime import date, datetime, timezone
import pytest
from pydantic import ValidationError

from app.models.policy_metadata import DeclaredPolicyMetadata, DocumentMetadataRecord
from app.parsers.policy_frontmatter import parse_declared_policy_metadata

def test_accept_legal_policy_metadata() -> None:
    policy_metadata = DeclaredPolicyMetadata(
        document_id="DOC-001",
        source_filename="DOC-001",
        version="v1.0",
        status="active",
        effective_date="2022-08-01",
    )
    assert policy_metadata.effective_date == date(2022, 8, 1)


def test_reject_policy_metadata_with_illegal_document_id() -> None:
    with pytest.raises(ValidationError):
        DeclaredPolicyMetadata(
            document_id="doc-011",
            source_filename="DOC-001",
            version="v1.0",
            status="active",
            effective_date="2022-08-01",
        )


def test_reject_policy_metadata_with_illegal_status() -> None:
    with pytest.raises(ValidationError):
        DeclaredPolicyMetadata(
            document_id="DOC-001",
            source_filename="DOC-001",
            version="v1.0",
            status="archived",
            effective_date="2022-08-01",
        )


def test_reject_policy_metadata_with_no_version() -> None:
    with pytest.raises(ValidationError):
        DeclaredPolicyMetadata(
            document_id="DOC-001",
            source_filename="DOC-001",
            status="active",
            effective_date="2022-08-01",
        )


def test_accept_legal_frontmatter_for_document_metadata_record() -> None:
    record = DocumentMetadataRecord(
        document_id="doc-test",
        source_filename="DOC-011_加班餐费补贴规定.md",
        stored_filename="doc-test.md",
        content_hash="a" * 64,
        size_bytes=100,
        policy_id="DOC-011",
        version="3.0",
        status="active",
        effective_date="2022-08-01",
        metadata_source="frontmatter",
    )
    assert record.metadata_source == "frontmatter"


def test_accept_no_frontmatter_for_document_metadata_record() -> None:
    record = DocumentMetadataRecord(
        document_id="doc-test",
        source_filename="DOC-011_加班餐费补贴规定.md",
        stored_filename="doc-test.md",
        content_hash="a" * 64,
        size_bytes=100,
        policy_id=None,
        version=None,
        status=None,
        effective_date=None,
        metadata_source="unavailable",
    )
    assert record.metadata_source == "unavailable"


def test_reject_frontmatter_with_none_version_for_document_metadata_record() -> None:
    with pytest.raises(ValidationError):
        DocumentMetadataRecord(
        document_id="doc-test",
        source_filename="DOC-011_加班餐费补贴规定.md",
        stored_filename="doc-test.md",
        content_hash="a" * 64,
        size_bytes=100,
        policy_id="DOC-011",
        status="active",
        effective_date="2022-08-01",
        metadata_source="frontmatter",
    )


def test_reject_unavailable_with_active_status_for_document_metadata_record() -> None:
    with pytest.raises(ValidationError):
        DocumentMetadataRecord(
            document_id="doc-test",
            source_filename="DOC-011_加班餐费补贴规定.md",
            stored_filename="doc-test.md",
            content_hash="a" * 64,
            size_bytes=100,
            policy_id=None,
            version=None,
            status="active",
            effective_date=None,
            metadata_source="unavailable",
        )


def test_accept_source_snapshot_with_unknown_validity() -> None:
    record = DocumentMetadataRecord(
        document_id="SYSU-006",
        source_filename="SYSU-006.md",
        stored_filename="SYSU-006.md",
        content_hash="b" * 64,
        size_bytes=100,
        version="travel-policy-corpus",
        status="validity_unknown",
        metadata_source="corpus_manifest",
        source_title="住宿费标准表",
        source_url="https://example.edu/SYSU-006",
        snapshot_at_utc=datetime(2026, 10, 15, tzinfo=timezone.utc),
    )

    assert record.policy_id is None
    assert record.effective_date is None
    assert record.status == "validity_unknown"


def test_accept_historical_source_snapshot_without_effective_date() -> None:
    record = DocumentMetadataRecord(
        document_id="SYSU-002",
        source_filename="SYSU-002.md",
        stored_filename="SYSU-002.md",
        content_hash="c" * 64,
        size_bytes=100,
        version="travel-policy-corpus",
        status="historical",
        metadata_source="corpus_manifest",
        source_title="中山大学差旅费管理办法（2022）",
        source_url="https://example.edu/SYSU-002",
        snapshot_at_utc="2026-10-15T10:58:15+00:00",
    )

    assert record.status == "historical"


def test_reject_source_snapshot_without_provenance() -> None:
    with pytest.raises(ValidationError, match="corpus_manifest"):
        DocumentMetadataRecord(
            document_id="SYSU-006",
            source_filename="SYSU-006.md",
            stored_filename="SYSU-006.md",
            content_hash="d" * 64,
            size_bytes=100,
            version="travel-policy-corpus",
            status="validity_unknown",
            metadata_source="corpus_manifest",
        )


def test_reject_active_source_snapshot_without_effective_date() -> None:
    with pytest.raises(ValidationError, match="生效日期"):
        DocumentMetadataRecord(
            document_id="SYSU-006",
            source_filename="SYSU-006.md",
            stored_filename="SYSU-006.md",
            content_hash="e" * 64,
            size_bytes=100,
            version="travel-policy-corpus",
            status="active",
            metadata_source="corpus_manifest",
            source_title="住宿费标准表",
            source_url="https://example.edu/SYSU-006",
            snapshot_at_utc="2026-10-15T10:58:15+00:00",
        )
