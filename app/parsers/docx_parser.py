from hashlib import sha256
from pathlib import Path
from zipfile import BadZipFile

from docx import Document as WordDocument
from docx.table import Table
from docx.text.paragraph import Paragraph

from app.models.document import ParsedDocument


def parse_docx(path: Path, document_id: str) -> ParsedDocument:
    try:
        word_document = WordDocument(path)
    except BadZipFile as error:
        raise ValueError(
            f"DOCX文件损坏或格式无效: {path.name}"
        ) from error

    paragraph_texts = []
    title = ""
    heading_title = ""
    first_paragraph_title = ""
    for block in word_document.iter_inner_content():
        if isinstance(block, Paragraph):
            paragraph_text = block.text.strip()
            if not paragraph_text:
                continue
            if first_paragraph_title == "":
                first_paragraph_title = paragraph_text
            if heading_title == "" and block.style.name == "Heading 1":
                heading_title = paragraph_text
            paragraph_texts.append(paragraph_text)
            if title == "" and block.style.name == "Title":
                title = paragraph_text

        elif isinstance(block, Table):
            for row in block.rows:
                cells = [cell.text.strip() for cell in row.cells]
                if any(cells):
                    paragraph_texts.append(" | ".join(cells))

    if not paragraph_texts:
        raise ValueError(f"DOCX文档内容为空：{path.name}")
    title = title or heading_title or first_paragraph_title or path.stem

    text = "\n".join(paragraph_texts)
    content_hash = sha256(text.encode("utf-8")).hexdigest()

    document = ParsedDocument(
        document_id=document_id,
        source_filename=path.name,
        page_number=None,
        title=title,
        text=text,
        content_hash=content_hash,
    )

    return document
