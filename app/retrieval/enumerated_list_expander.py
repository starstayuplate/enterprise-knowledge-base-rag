"""Complete a bounded enumerated list when an anchor hits its parent or item."""

from __future__ import annotations

import re

from app.models.chunk import ChunkRecord
from app.models.retrieval import SearchResult

PARENT_PATTERN = re.compile(
    r"(?:(?:以下|下列)(?:材料|情形|内容|事项)?|包括)[：:]\s*$"
)
ITEM_PATTERN = re.compile(
    r"^(?:[（(][一二三四五六七八九十]+[）)]|[①②③④⑤⑥⑦⑧⑨⑩])"
)


def _body(chunk: ChunkRecord) -> str:
    return chunk.text.split("\n", 1)[-1].strip()


def add_enumerated_list_companions(
    *,
    anchors: list[SearchResult],
    all_chunks: list[ChunkRecord],
    max_parent_lookback: int = 3,
    max_items_per_list: int = 10,
) -> list[SearchResult]:
    """Append all consecutive numbered items for an explicitly introduced list."""
    if max_parent_lookback < 0 or max_items_per_list <= 0:
        raise ValueError("列表回看范围和项目上限非法")
    if not anchors:
        return []

    chunks_by_document: dict[str, list[ChunkRecord]] = {}
    positions: dict[str, tuple[str, int]] = {}
    for chunk in all_chunks:
        chunks_by_document.setdefault(chunk.document_id, []).append(chunk)
    for document_id, chunks in chunks_by_document.items():
        chunks.sort(key=lambda item: item.chunk_index)
        for position, chunk in enumerate(chunks):
            positions[chunk.chunk_id] = (document_id, position)

    selected = list(anchors)
    seen = {result.chunk.chunk_id for result in selected}
    processed_parents: set[str] = set()
    for anchor in anchors:
        location = positions.get(anchor.chunk.chunk_id)
        if location is None:
            raise ValueError(f"锚点切片不在all_chunks中：{anchor.chunk.chunk_id}")
        document_id, position = location
        chunks = chunks_by_document[document_id]
        parent_position = None
        for candidate_position in range(
            position,
            max(-1, position - max_parent_lookback - 1),
            -1,
        ):
            if PARENT_PATTERN.search(_body(chunks[candidate_position])):
                parent_position = candidate_position
                break
        if parent_position is None:
            continue
        parent = chunks[parent_position]
        if parent.chunk_id in processed_parents:
            continue
        processed_parents.add(parent.chunk_id)

        # The parent often contains the rule that gives the following items
        # their meaning, so an item without its parent can be incomplete.
        if parent.chunk_id not in seen:
            seen.add(parent.chunk_id)
            selected.append(
                SearchResult(
                    rank=len(selected) + 1,
                    score=anchor.score,
                    chunk=parent,
                )
            )

        item_count = 0
        for candidate in chunks[parent_position + 1 :]:
            if not ITEM_PATTERN.match(_body(candidate)):
                break
            item_count += 1
            if candidate.chunk_id not in seen:
                seen.add(candidate.chunk_id)
                selected.append(
                    SearchResult(
                        rank=len(selected) + 1,
                        score=anchor.score,
                        chunk=candidate,
                    )
                )
            if item_count == max_items_per_list:
                break
    return selected
