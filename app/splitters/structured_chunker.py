"""Conservative, source-block-aware chunks for the V3 corpus.

The existing ``chunk_document`` path stays unchanged for an honest baseline.
This path keeps each HTML paragraph/table row atomic, labels rows only when a
recognizable header has the same number of cells, and retains PDF page IDs.
"""

from __future__ import annotations

import re

from app.models.chunk import ChunkRecord
from app.splitters.recursive_splitter import split_text_recursively
from app.splitters.table_row_formatter import label_table_row
from app.splitters.token_counter import count_tokens


SECTION_HEADING = re.compile(r"^[一二三四五六七八九十百]+、")
HEADER_LABELS = {
    "费用类别",
    "分类",
    "城市",
    "人员岗位职级",
    "飞机",
    "火车",
    "高铁/城际G/C",
    "动车D",
    "开支标准及要求",
    "房间标准",
    "费用标准",
}


def _cells(text: str) -> list[str]:
    return [cell.strip() for cell in text.split("|")]


def _is_header(text: str) -> bool:
    cells = _cells(text)
    return len(cells) >= 2 and sum(cell in HEADER_LABELS for cell in cells) >= 2


def _is_self_labelled_row(text: str) -> bool:
    cells = _cells(text)
    return len(cells) >= 2 and all("：" in cell for cell in cells[:2])


def chunk_source_blocks(
    *,
    corpus_version: str,
    source_id: str,
    source_filename: str,
    title: str,
    blocks: list[dict],
    tokenizer,
    chunk_size: int,
    chunk_overlap: int,
) -> list[ChunkRecord]:
    """Turn one source's ordered blocks into traceable evidence chunks.

    A table row is never cut inside a cell. An unusually long row may exceed
    ``chunk_size``; the later report must show this rather than hide it.
    """
    if not all((corpus_version, source_id, source_filename, title)):
        raise ValueError("语料版本、来源ID、文件名和标题均不能为空")
    if chunk_size <= 0 or not 0 <= chunk_overlap < chunk_size:
        raise ValueError("切片大小或重叠量非法")

    records: list[ChunkRecord] = []
    seen_block_ids: set[str] = set()
    heading_path = [title]
    active_header: tuple[str, str] | None = None

    for block in blocks:
        block_id = str(block.get("block_id", "")).strip()
        block_type = str(block.get("type", "")).strip()
        body = str(block.get("text", "")).strip()
        if not block_id or block_id in seen_block_ids:
            raise ValueError("来源块ID为空或重复")
        if block_type not in {"paragraph", "table_row", "pdf_page"}:
            raise ValueError(f"不支持的来源块类型：{block_type}")
        seen_block_ids.add(block_id)
        if not body:
            continue

        source_block_ids = [block_id]
        if block_type == "paragraph":
            active_header = None
            if SECTION_HEADING.match(body):
                heading_path = [title, body]
        elif block_type == "table_row":
            if _is_header(body):
                active_header = (block_id, body)
                body = f"表头：{body}"
            elif active_header is not None and not _is_self_labelled_row(body):
                header_id, header_text = active_header
                if len(_cells(header_text)) == len(_cells(body)):
                    body = label_table_row(header_text, body)
                    source_block_ids.append(header_id)

        prefix = "标题路径：" + " > ".join(heading_path)
        text_budget = chunk_size - len(prefix) - 1
        if text_budget <= 0:
            raise ValueError("chunk_size不足以容纳标题路径")

        if block_type == "table_row" or len(body) <= text_budget:
            parts = [body]
        else:
            safe_overlap = min(chunk_overlap, text_budget - 1)
            parts = split_text_recursively(body, text_budget, safe_overlap)

        page_number = block.get("page_number")
        if page_number is not None and (
            isinstance(page_number, bool) or not isinstance(page_number, int)
        ):
            raise ValueError("页码必须是整数或空值")

        for part_index, part in enumerate(parts):
            if not part.strip():
                continue
            chunk_text = prefix + "\n" + part
            records.append(
                ChunkRecord(
                    chunk_id=f"{source_id}-{block_id}-part-{part_index:02d}",
                    document_id=source_id,
                    source_filename=source_filename,
                    page_number=page_number,
                    title=title,
                    text=chunk_text,
                    chunk_index=len(records),
                    token_count=count_tokens(chunk_text, tokenizer),
                    corpus_version=corpus_version,
                    source_block_ids=list(source_block_ids),
                    heading_path=list(heading_path),
                    chunk_strategy="structure_first_v1",
                )
            )

    return records
