"""从已登记文档生成只读制度元数据响应。"""

from hashlib import sha256
from pathlib import Path

from app.models.document import DocumentRecord
from app.models.policy_metadata import DocumentMetadataRecord
from app.parsers.policy_frontmatter import (
    parse_declared_policy_metadata,
)


class DocumentContentMismatchError(RuntimeError):
    pass


def validate_document_content(
    record: DocumentRecord,
    content: bytes,
) -> None:
    actual_hash = sha256(content).hexdigest()

    if actual_hash != record.content_hash:
        raise DocumentContentMismatchError(
            "文档内容与清单记录不一致"
        )


def build_unavailable_metadata_record(
    record: DocumentRecord,
) -> DocumentMetadataRecord:
    return DocumentMetadataRecord(
        **record.model_dump(),
        metadata_source="unavailable",
    )


def build_document_metadata_record(
    record: DocumentRecord,
    content: bytes,
) -> DocumentMetadataRecord:
    validate_document_content(
        record=record,
        content=content,
    )

    suffix = Path(
        record.source_filename
    ).suffix.lower()

    if suffix != ".md":
        return build_unavailable_metadata_record(record)

    try:
        text = content.decode("utf-8")
        declared = parse_declared_policy_metadata(text)
    except ValueError:
        return build_unavailable_metadata_record(record)

    if declared.source_filename != record.source_filename:
        return build_unavailable_metadata_record(record)

    return DocumentMetadataRecord(
        **record.model_dump(),
        policy_id=declared.document_id,
        version=declared.version,
        status=declared.status,
        effective_date=declared.effective_date,
        metadata_source="frontmatter",
    )
