from pathlib import Path
from hashlib import sha256

import pytest

from app.parsers.markdown_parser import parse_markdown


def test_parse_markdown_returns_unified_document(tmp_path: Path) -> None:
    source_text = "# 测试制度\n\n这是测试正文。\n"
    path = tmp_path / "policy.md"
    path.write_text(source_text, encoding="utf-8")

    result = parse_markdown(path, "DOC-TEST")

    assert result.document_id == "DOC-TEST"
    assert result.source_filename == "policy.md"
    assert result.page_number is None
    assert result.title == "测试制度"
    assert result.text == source_text
    assert len(result.content_hash) == 64
    assert result.content_hash == sha256(
        source_text.encode("utf-8")
    ).hexdigest()


def test_parse_markdown_excludes_frontmatter_from_retrieval_text(
    tmp_path: Path,
) -> None:
    source_text = (
        "---\n"
        "document_id: DOC-011\n"
        "department: 人力资源部\n"
        "status: active\n"
        "---\n\n"
        "# 加班餐费补贴规定\n\n"
        "申请人应提供审批记录和合规发票。\n"
    )
    path = tmp_path / "policy.md"
    path.write_text(source_text, encoding="utf-8")

    result = parse_markdown(path, "DOC-TEST")

    assert result.title == "加班餐费补贴规定"
    assert result.text == (
        "# 加班餐费补贴规定\n\n"
        "申请人应提供审批记录和合规发票。\n"
    )
    assert "document_id" not in result.text
    assert "department" not in result.text
    assert result.content_hash == sha256(
        source_text.encode("utf-8")
    ).hexdigest()


def test_parse_markdown_rejects_unclosed_frontmatter(
    tmp_path: Path,
) -> None:
    path = tmp_path / "policy.md"
    path.write_text(
        "---\nstatus: active\n# 测试制度\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="frontmatter没有结束"):
        parse_markdown(path, "DOC-TEST")


def test_parser_empty_markdown(tmp_path: Path) -> None:
    source_text = "  \n\n"
    path = tmp_path / "empty.md"
    path.write_text(source_text, encoding="utf-8")
    with pytest.raises(ValueError, match="文档内容为空"):
        parse_markdown(path, "EMPTY")


def test_parser_empty_title_markdown(tmp_path: Path) -> None:
    source_text = "这是一份没有一级标题的制度。\n"
    path = tmp_path / "missing_title.md"
    path.write_text(source_text, encoding="utf-8")
    with pytest.raises(ValueError, match="文档缺少一级标题"):
        parse_markdown(path, "MISSING-TITLE")
