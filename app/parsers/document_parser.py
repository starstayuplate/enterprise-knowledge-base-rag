from pathlib import Path

from app.models.document import ParsedDocument
from app.parsers.pdf_parser import parse_pdf
from app.parsers.docx_parser import parse_docx
from app.parsers.markdown_parser import parse_markdown


def parse_document(
    path: Path,
    document_id: str,
) -> list[ParsedDocument]:
    suffix = path.suffix.lower()
    if suffix == ".md":
        return [parse_markdown(path, document_id)]
    if suffix == ".pdf":
        return parse_pdf(path, document_id)
    if suffix == ".docx":
        return [parse_docx(path, document_id)]

    raise ValueError(f"不支持的文件格式：{suffix}")