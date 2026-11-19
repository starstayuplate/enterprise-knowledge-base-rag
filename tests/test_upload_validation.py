from app.documents.validation import validate_content, validate_filename
import pytest


def test_markdown_filename_is_accepted() -> None:
    assert validate_filename("policy.md") == "policy.md"


def test_path_components_are_rejected() -> None:
    with pytest.raises(ValueError, match="文件名包含路径"):
        validate_filename(r"..\outside.md")


def test_unsupported_suffix_is_rejected() -> None:
    with pytest.raises(ValueError, match="不支持的文件格式"):
        validate_filename("notes.txt")


def test_empty_content_is_rejected() -> None:
    with pytest.raises(ValueError, match="文件内容为空"):
        validate_content(b"")


def test_content_larger_than_limit_is_rejected() -> None:
    with pytest.raises(ValueError, match="文件大小超过限制"):
        validate_content(b"123456789", max_bytes=8)


def test_same_content_produces_same_hash() -> None:
    first = validate_content(b"same")
    second = validate_content(b"same")

    assert first == second
    assert len(first) == 64

def test_content_at_limit_is_accepted() -> None:
    digest = validate_content(b"12345678", max_bytes=8)

    assert len(digest) == 64
