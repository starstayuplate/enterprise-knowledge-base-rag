from hashlib import sha256
from pathlib import Path

from app.models.document import ParsedDocument


def _remove_frontmatter(text: str) -> str:
    """从检索正文中移除可单独解析的YAML头信息。"""

    lines = text.splitlines(keepends=True)
    if not lines or lines[0].strip() != "---":
        return text

    for index, line in enumerate(lines[1:], start=1):
        if line.strip() == "---":
            return "".join(lines[index + 1:]).lstrip("\r\n")

    raise ValueError("Markdown文档frontmatter没有结束")


def parse_markdown(path: Path, document_id: str) -> ParsedDocument:
    text = path.read_text(encoding="utf-8")
    body_text = _remove_frontmatter(text)
    title = ""
    if text.strip() == "":
        raise ValueError(f"Markdown文档内容为空: {path.name}")

    for line in body_text.splitlines():
        if line.startswith("# "):
            title = line.removeprefix("# ").strip()
            break

    if title == "":
        raise ValueError(f"Markdown文档缺少一级标题: {path.name}")

    content_hash = sha256(text.encode("utf-8")).hexdigest()
    document = ParsedDocument(
        document_id=document_id,
        source_filename=path.name,
        page_number=None,
        title=title,
        text=body_text,
        content_hash=content_hash,
    )

    return document
