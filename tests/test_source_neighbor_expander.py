import pytest

from app.models.chunk import ChunkRecord
from app.models.retrieval import SearchResult
from app.retrieval.source_neighbor_expander import pack_source_neighbors


def _chunk(document_id: str, index: int, block_id: str) -> ChunkRecord:
    return ChunkRecord(
        chunk_id=f"{document_id}-{block_id}",
        document_id=document_id,
        source_filename=f"{document_id}.md",
        page_number=None,
        title=document_id,
        text=f"正文{block_id}",
        chunk_index=index,
        token_count=2,
        corpus_version="corpus-v1",
        source_block_ids=[block_id],
        heading_path=[document_id],
        chunk_strategy="structure_first_v1",
    )


def _result(chunk: ChunkRecord, rank: int) -> SearchResult:
    return SearchResult(rank=rank, score=1 / rank, chunk=chunk)


def test_packs_same_source_neighbors_without_crossing_document() -> None:
    a = [_chunk("A", index, f"B{index}") for index in range(4)]
    b = [_chunk("B", index, f"B{index}") for index in range(2)]

    packed = pack_source_neighbors(
        anchors=[_result(a[1], 1), _result(b[0], 2)],
        all_chunks=a + b,
        neighbors_before=0,
        neighbors_after=1,
    )

    assert [item.chunk.source_block_ids for item in packed] == [
        ["B1", "B2"],
        ["B0", "B1"],
    ]
    assert packed[0].chunk.document_id == "A"
    assert packed[1].chunk.document_id == "B"


def test_merges_overlapping_windows_and_keeps_best_anchor_order() -> None:
    chunks = [_chunk("A", index, f"B{index}") for index in range(5)]

    packed = pack_source_neighbors(
        anchors=[_result(chunks[3], 1), _result(chunks[1], 2)],
        all_chunks=chunks,
        neighbors_before=1,
        neighbors_after=1,
    )

    assert len(packed) == 1
    assert packed[0].chunk.source_block_ids == ["B0", "B1", "B2", "B3", "B4"]
    assert packed[0].score == 1.0


def test_rejects_unknown_or_duplicate_anchors() -> None:
    chunks = [_chunk("A", 0, "B0")]
    unknown = _chunk("A", 1, "B1")

    with pytest.raises(ValueError, match="不在all_chunks"):
        pack_source_neighbors(
            anchors=[_result(unknown, 1)],
            all_chunks=chunks,
            neighbors_before=0,
            neighbors_after=1,
        )

    with pytest.raises(ValueError, match="anchors中的chunk_id不能重复"):
        pack_source_neighbors(
            anchors=[_result(chunks[0], 1), _result(chunks[0], 2)],
            all_chunks=chunks,
            neighbors_before=0,
            neighbors_after=1,
        )


def test_rejects_negative_window() -> None:
    with pytest.raises(ValueError, match="不能为负数"):
        pack_source_neighbors(
            anchors=[],
            all_chunks=[],
            neighbors_before=-1,
            neighbors_after=0,
        )


def test_packs_legacy_chunks_without_chunk_strategy() -> None:
    chunk = _chunk("A", 0, "B0").model_copy(
        update={"chunk_strategy": None}
    )

    packed = pack_source_neighbors(
        anchors=[_result(chunk, 1)],
        all_chunks=[chunk],
        neighbors_before=0,
        neighbors_after=1,
    )

    assert packed[0].chunk.chunk_strategy == "legacy+neighbor_b0_a1"
