from hashlib import sha256
from pathlib import Path
from collections import Counter

import pymupdf

from app.models.document import ParsedDocument


GENERIC_TITLES = {
    "microsoft word",
    "microsoft powerpoint",
    "powerpoint 演示文稿",
    "untitled",
    "无标题",
}


def _is_generic_title(title: str) -> bool:
    normalized = " ".join(title.casefold().split())
    return normalized in GENERIC_TITLES or normalized.startswith(
        ("microsoft word -", "microsoft powerpoint -")
    )


def _fallback_title(page_records: list[tuple[int, list[tuple]]], path: Path) -> str:
    if page_records[0][0] == 1:
        for block in page_records[0][1]:
            for line in block[4].splitlines():
                candidate = " ".join(line.split())
                if candidate and len(candidate) <= 120:
                    return candidate
    return path.stem


def parse_pdf(path: Path, document_id: str) -> list[ParsedDocument]:
    page_records: list[tuple[int, list[tuple]]] = []
    try:
        with pymupdf.open(path) as pdf:
            title = (pdf.metadata.get("title") or "").strip()
            for page in pdf:
                blocks = [
                    block
                    for block in page.get_text("blocks", sort=True)
                    if block[4].strip()
                ]
                if not blocks:
                    continue
                page_records.append((page.number + 1, blocks))
            if not page_records:
                raise ValueError(
                    f"PDF没有可提取文字，可能是扫描件：{path.name}"
                )
            if not title or _is_generic_title(title):
                title = _fallback_title(page_records, path)

            boundary_counts: Counter[tuple[str, str]] = Counter()
            for page_number, blocks in page_records:
                page = pdf[page_number - 1]
                seen_on_page: set[tuple[str, str]] = set()
                for block in blocks:
                    value = " ".join(block[4].split())
                    if len(value) > 80:
                        continue
                    band = (
                        "top"
                        if block[1] < page.rect.height * 0.08
                        else "bottom"
                        if block[3] > page.rect.height * 0.92
                        else ""
                    )
                    if band:
                        seen_on_page.add((band, value))
                boundary_counts.update(seen_on_page)

            repeated = {
                key
                for key, count in boundary_counts.items()
                if count >= 3 and count >= len(page_records) * 0.5
            }
            cleaned_pages: list[tuple[int, str]] = []
            for page_number, blocks in page_records:
                page = pdf[page_number - 1]
                kept: list[str] = []
                for block in blocks:
                    value = " ".join(block[4].split())
                    band = (
                        "top"
                        if block[1] < page.rect.height * 0.08
                        else "bottom"
                        if block[3] > page.rect.height * 0.92
                        else ""
                    )
                    if (band, value) not in repeated:
                        kept.append(block[4].strip())
                page_text = "\n".join(kept).strip()
                if page_text:
                    cleaned_pages.append((page_number, page_text))
    except pymupdf.FileDataError as error:
        raise ValueError(
            f"PDF文件损坏或格式无效：{path.name}"
        ) from error

    if not cleaned_pages:
        raise ValueError(f"PDF仅含重复页眉页脚：{path.name}")
    pdf_text = "\n\n".join(text for _, text in cleaned_pages)

    content_hash = sha256(pdf_text.encode("utf-8")).hexdigest()

    documents: list[ParsedDocument] = []
    for page_number, page_text in cleaned_pages:
        documents.append(
            ParsedDocument(
                document_id=document_id,
                source_filename=path.name,
                page_number=page_number,
                title=title,
                text=page_text,
                content_hash=content_hash,
            )
        )

    return documents
