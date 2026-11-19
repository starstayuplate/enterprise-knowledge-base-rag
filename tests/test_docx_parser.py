from hashlib import sha256
from pathlib import Path

import pytest
from docx import Document as WordDocument

from app.parsers.docx_parser import parse_docx


def test_parse_docx_returns_unified_document(tmp_path: Path) -> None:
    path = tmp_path / "policy.docx"

    word_document = WordDocument()
    word_document.add_paragraph("测试制度", style="Title")
    word_document.add_paragraph("这是测试正文。")
    word_document.save(path)

    document = parse_docx(path, "DOCX-TEST")
    assert document.document_id == "DOCX-TEST"
    assert document.source_filename == "policy.docx"
    assert document.page_number is None
    assert document.title == "测试制度"
    assert document.text == "测试制度\n这是测试正文。"
    assert document.content_hash == sha256(document.text.encode("utf-8")).hexdigest()


def test_empty_docx_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "empty.docx"
    word_document = WordDocument()
    word_document.save(path)
    with pytest.raises(ValueError, match="文档内容为空"):
        parse_docx(path, "DOCX-EMPTY")


def test_docx_without_title_uses_heading_fallback(tmp_path: Path) -> None:
    path = tmp_path / "no_title.docx"
    word_document = WordDocument()
    word_document.add_paragraph("报销说明", style="Heading 1")
    word_document.add_paragraph("单位已统一购买的，不重复报销。")
    word_document.save(path)

    document = parse_docx(path, "DOCX-NoTitle")
    assert document.title == "报销说明"
    assert document.text == "报销说明\n单位已统一购买的，不重复报销。"


def test_docx_without_styled_title_uses_first_nonempty_paragraph(tmp_path: Path) -> None:
    path = tmp_path / "plain_title.docx"
    word_document = WordDocument()
    word_document.add_paragraph("   ")
    table = word_document.add_table(rows=1, cols=2)
    table.cell(0, 0).text = "项目"
    table.cell(0, 1).text = "标准"
    word_document.add_paragraph("报销说明")
    word_document.add_paragraph("这是正文。")
    word_document.save(path)

    document = parse_docx(path, "DOCX-PlainTitle")
    assert document.title == "报销说明"
    assert document.text.splitlines() == ["项目 | 标准", "报销说明", "这是正文。"]


def test_docx_with_only_table_uses_filename_fallback(tmp_path: Path) -> None:
    path = tmp_path / "table_only.docx"
    word_document = WordDocument()
    table = word_document.add_table(rows=1, cols=2)
    table.cell(0, 0).text = "项目"
    table.cell(0, 1).text = "标准"
    word_document.save(path)

    document = parse_docx(path, "DOCX-TableOnly")
    assert document.title == "table_only"
    assert document.text == "项目 | 标准"


def test_docx_title_style_takes_priority_over_earlier_heading(tmp_path: Path) -> None:
    path = tmp_path / "title_priority.docx"
    word_document = WordDocument()
    word_document.add_paragraph("章节标题", style="Heading 1")
    word_document.add_paragraph("正式标题", style="Title")
    word_document.save(path)

    document = parse_docx(path, "DOCX-TitlePriority")
    assert document.title == "正式标题"
    assert document.text == "章节标题\n正式标题"


def test_docx_keeps_paragraph_and_table_order(tmp_path: Path) -> None:
    path = tmp_path / "mixed.docx"
    word_document = WordDocument()
    word_document.add_paragraph("报销说明", style="Heading 1")
    table = word_document.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "项目"
    table.cell(0, 1).text = "标准"
    table.cell(1, 0).text = "交通保险"
    table.cell(1, 1).text = "每人次最高50元"
    word_document.add_paragraph("单位已统一购买的，不重复报销。")
    word_document.save(path)

    document = parse_docx(path, "DOCX-Mixed")
    assert document.title == "报销说明"
    assert document.text.splitlines() == [
        "报销说明",
        "项目 | 标准",
        "交通保险 | 每人次最高50元",
        "单位已统一购买的，不重复报销。",
    ]


def test_docx_keeps_table_between_paragraphs_with_title(tmp_path: Path) -> None:
    path = tmp_path / "table_order.docx"
    word_document = WordDocument()
    word_document.add_paragraph("报销说明", style="Title")
    table = word_document.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "项目"
    table.cell(0, 1).text = "标准"
    table.cell(1, 0).text = "交通保险"
    table.cell(1, 1).text = "每人次最高50元"
    word_document.add_paragraph("单位已统一购买的，不重复报销。")
    word_document.save(path)

    document = parse_docx(path, "DOCX-TableOrder")
    assert document.text.splitlines() == [
        "报销说明",
        "项目 | 标准",
        "交通保险 | 每人次最高50元",
        "单位已统一购买的，不重复报销。",
    ]


def test_corrupt_docx_is_reported(tmp_path: Path) -> None:
    path = tmp_path / "not_real.docx"
    path.write_bytes(b"not a real docx")
    with pytest.raises(ValueError, match="损坏或格式无效"):
        parse_docx(path, "DOCX-NotReal")
