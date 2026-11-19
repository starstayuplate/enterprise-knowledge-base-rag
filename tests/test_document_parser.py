from pathlib import Path

import pytest

from app.parsers.document_parser import parse_document


def test_uppercase_markdown_suffix_is_supported(tmp_path: Path) -> None:
    path = tmp_path / "policy.MD"
    path.write_text("# 测试制度\n\n正文\n", encoding="utf-8")
    result = parse_document(path, "DOC-TEST")
    assert len(result) == 1
    assert result[0].title == "测试制度"


def test_unsupported_format_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "policy.txt"
    path.write_text("# 测试制度\n\n正文\n")
    with pytest.raises(ValueError, match="不支持的文件格式"):
        parse_document(path, "DOC-TEST")
