"""Pack ranked anchors with nearby chunks from the same source document."""

from __future__ import annotations

from dataclasses import dataclass

from app.models.chunk import ChunkRecord
from app.models.retrieval import SearchResult


@dataclass
class _Range:
    document_id: str
    start: int
    end: int
    best_rank: int
    score: float


def _merge_ranges(ranges: list[_Range]) -> list[_Range]:
    merged: list[_Range] = []
    for current in sorted(ranges, key=lambda item: (item.document_id, item.start, item.end)):
        if (
            merged
            and merged[-1].document_id == current.document_id
            and current.start <= merged[-1].end + 1
        ):
            previous = merged[-1]
            previous.end = max(previous.end, current.end)
            if current.best_rank < previous.best_rank:
                previous.best_rank = current.best_rank
                previous.score = current.score
            continue
        merged.append(current)
    return merged


def pack_source_neighbors(
    *,
    anchors: list[SearchResult],
    all_chunks: list[ChunkRecord],
    neighbors_before: int,
    neighbors_after: int,
) -> list[SearchResult]:
    """Merge each anchor and its bounded same-source neighbours into context packs.

    The operation never looks at expected evidence or reference answers. Overlapping
    windows are merged so the same chunk is not repeated in the generated context.
    """
    if neighbors_before < 0 or neighbors_after < 0:
        raise ValueError("相邻窗口不能为负数")
    if not anchors:
        return []

    chunks_by_document: dict[str, list[ChunkRecord]] = {}
    chunks_by_id: dict[str, ChunkRecord] = {}
    for chunk in all_chunks:
        if chunk.chunk_id in chunks_by_id:
            raise ValueError("all_chunks中的chunk_id不能重复")
        chunks_by_id[chunk.chunk_id] = chunk
        chunks_by_document.setdefault(chunk.document_id, []).append(chunk)
    for chunks in chunks_by_document.values():
        chunks.sort(key=lambda chunk: chunk.chunk_index)

    positions: dict[str, tuple[str, int]] = {}
    for document_id, chunks in chunks_by_document.items():
        for position, chunk in enumerate(chunks):
            positions[chunk.chunk_id] = (document_id, position)

    ranges: list[_Range] = []
    seen_anchor_ids: set[str] = set()
    for anchor in anchors:
        chunk_id = anchor.chunk.chunk_id
        if chunk_id in seen_anchor_ids:
            raise ValueError("anchors中的chunk_id不能重复")
        seen_anchor_ids.add(chunk_id)
        if chunk_id not in positions:
            raise ValueError(f"锚点切片不在all_chunks中：{chunk_id}")
        document_id, position = positions[chunk_id]
        source_chunks = chunks_by_document[document_id]
        ranges.append(
            _Range(
                document_id=document_id,
                start=max(0, position - neighbors_before),
                end=min(len(source_chunks) - 1, position + neighbors_after),
                best_rank=anchor.rank,
                score=anchor.score,
            )
        )

    packs: list[tuple[int, float, ChunkRecord]] = []
    for item in _merge_ranges(ranges):
        selected = chunks_by_document[item.document_id][item.start : item.end + 1]
        first = selected[0]
        block_ids: list[str] = []
        seen_block_ids: set[str] = set()
        for chunk in selected:
            for block_id in chunk.source_block_ids:
                if block_id not in seen_block_ids:
                    seen_block_ids.add(block_id)
                    block_ids.append(block_id)
        page_numbers = {chunk.page_number for chunk in selected}
        strategies = {chunk.chunk_strategy for chunk in selected}
        base_strategy = (
            next(iter(strategies)) if len(strategies) == 1 else "mixed"
        )
        if base_strategy is None:
            # Older upload-mode indexes predate chunk_strategy metadata.
            # Keep those documents searchable after upgrading the retriever.
            base_strategy = "legacy"
        pack = ChunkRecord(
            chunk_id=(
                f"{item.document_id}-context-{selected[0].chunk_index:03d}"
                f"-{selected[-1].chunk_index:03d}"
            ),
            document_id=item.document_id,
            source_filename=first.source_filename,
            page_number=next(iter(page_numbers)) if len(page_numbers) == 1 else None,
            title=first.title,
            text="\n\n".join(chunk.text for chunk in selected),
            chunk_index=selected[0].chunk_index,
            token_count=sum(chunk.token_count for chunk in selected),
            corpus_version=first.corpus_version,
            source_block_ids=block_ids,
            heading_path=first.heading_path,
            chunk_strategy=(
                base_strategy
                + f"+neighbor_b{neighbors_before}_a{neighbors_after}"
            ),
        )
        packs.append((item.best_rank, item.score, pack))

    packs.sort(key=lambda item: (item[0], item[2].chunk_id))
    return [
        SearchResult(rank=rank, score=score, chunk=chunk)
        for rank, (_, score, chunk) in enumerate(packs, start=1)
    ]
