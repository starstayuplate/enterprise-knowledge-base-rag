from hashlib import sha256
from pathlib import Path

import pymupdf
import pytest

from app.parsers.pdf_parser import parse_pdf


def test_parse_pdf_returns_one_document_per_page(tmp_path: Path) -> None:
    path = tmp_path / "policy.pdf"
    with pymupdf.open() as pdf:
        pdf.set_metadata({"title": "Test Policy"})
        page1 = pdf.new_page()
        page1.insert_text((72, 72), "Page one")
        page2 = pdf.new_page()
        page2.insert_text((72, 72), "Page two")
        pdf.save(path)

    documents = parse_pdf(path, "PDF-TEST")

    assert len(documents) == 2
    assert documents[0].document_id == documents[1].document_id == "PDF-TEST"
    assert documents[0].source_filename == documents[1].source_filename == "policy.pdf"
    assert documents[0].page_number == 1 and documents[1].page_number == 2
    assert documents[0].title == documents[1].title == "Test Policy"
    assert documents[0].text == "Page one" and documents[1].text == "Page two"

    expected_hash = sha256(
    "Page one\n\nPage two".encode("utf-8")
    ).hexdigest()
    assert documents[0].content_hash == documents[1].content_hash
    assert documents[0].content_hash == expected_hash


def test_pdf_without_extractable_text_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "NO-Text.pdf"
    with pymupdf.open() as pdf:
        pdf.set_metadata({"title": "空文档"})
        pdf.new_page()
        pdf.save(path)

    with pytest.raises(ValueError, match="没有可提取文字"):
        parse_pdf(path, "No-TEXT")


def test_pdf_without_title_metadata_uses_first_visible_line(tmp_path: Path) -> None:
    path = tmp_path / "NO-Title.pdf"
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_text((72,72),"Policy body")
        pdf.save(path)

    documents = parse_pdf(path, "No-TITLE")
    assert documents[0].title == "Policy body"


def test_pdf_generic_title_uses_page_heading(tmp_path: Path) -> None:
    path = tmp_path / "slides.pdf"
    with pymupdf.open() as pdf:
        pdf.set_metadata({"title": "PowerPoint 演示文稿"})
        page = pdf.new_page()
        page.insert_text((72, 72), "Travel Policy")
        pdf.save(path)
    assert parse_pdf(path, "SLIDES")[0].title == "Travel Policy"


def test_pdf_image_only_cover_does_not_treat_later_body_as_title(
    tmp_path: Path,
) -> None:
    path = tmp_path / "training-guide.pdf"
    with pymupdf.open() as pdf:
        pdf.new_page()
        second_page = pdf.new_page()
        second_page.insert_text((72, 72), "Chapter body")
        pdf.save(path)
    assert parse_pdf(path, "GUIDE")[0].title == "training-guide"


def test_pdf_sorts_text_blocks_and_removes_repeated_page_header(
    tmp_path: Path,
) -> None:
    path = tmp_path / "ordered.pdf"
    with pymupdf.open() as pdf:
        pdf.set_metadata({"title": "Order Test"})
        for number in range(3):
            page = pdf.new_page()
            page.insert_text((72, 24), "Repeated Header")
            page.insert_text((72, 180), f"Bottom {number}")
            page.insert_text((72, 95), f"Top {number}")
        pdf.save(path)

    documents = parse_pdf(path, "ORDERED")
    assert len(documents) == 3
    assert documents[0].text == "Top 0\nBottom 0"
    assert all("Repeated Header" not in document.text for document in documents)


def test_corrupt_pdf_is_reported(tmp_path: Path) -> None:
    path = tmp_path / "Corrupt.pdf"
    path.write_bytes(b"not a real pdf")

    with pytest.raises(ValueError, match="损坏或格式无效"):
        parse_pdf(path, "CORRUPT-PDF")
