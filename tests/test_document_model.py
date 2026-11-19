import pytest
from pydantic import ValidationError

from app.models.document import ParsedDocument


def test_short_content_hash_is_rejected() -> None:
    content_hash = "abc"

    with pytest.raises(ValidationError):
        ParsedDocument(
            document_id="DOC-TEST",
            source_filename="policy.md",
            page_number=None,
            title="测试制度",
            text="测试正文",
            content_hash=content_hash,
        )


def test_non_hex_content_hash_is_rejected() -> None:
    content_hash = "g" * 64

    with pytest.raises(ValidationError):
        ParsedDocument(
            document_id="DOC-TEST",
            source_filename="policy.md",
            page_number=None,
            title="测试制度",
            text="测试正文",
            content_hash=content_hash,
        )
