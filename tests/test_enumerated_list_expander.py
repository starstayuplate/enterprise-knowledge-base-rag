from app.models.chunk import ChunkRecord
from app.models.retrieval import SearchResult
from app.retrieval.enumerated_list_expander import add_enumerated_list_companions


def _chunk(index: int, block_id: str, body: str) -> ChunkRecord:
    return ChunkRecord(
        chunk_id=f"DOC-{block_id}",
        document_id="DOC",
        source_filename="DOC.md",
        page_number=None,
        title="制度",
        text=f"标题路径：制度\n{body}",
        chunk_index=index,
        token_count=10,
        source_block_ids=[block_id],
        heading_path=["制度"],
    )


def test_adds_all_consecutive_items_but_stops_at_next_article() -> None:
    chunks = [
        _chunk(0, "B1", "报销时还须提供以下材料："),
        _chunk(1, "B2", "（一）签名收据。"),
        _chunk(2, "B3", "（二）车辆行驶证复印件。"),
        _chunk(3, "B4", "（三）车主身份证复印件。"),
        _chunk(4, "B5", "第十二条人身意外保险费。"),
    ]
    anchors = [SearchResult(rank=1, score=1.0, chunk=chunks[1])]

    expanded = add_enumerated_list_companions(anchors=anchors, all_chunks=chunks)

    assert [result.chunk.chunk_id for result in expanded] == [
        "DOC-B2",
        "DOC-B1",
        "DOC-B3",
        "DOC-B4",
    ]


def test_does_not_expand_unintroduced_numbered_text() -> None:
    chunks = [
        _chunk(0, "B1", "普通说明。"),
        _chunk(1, "B2", "（一）孤立条目。"),
    ]
    anchors = [SearchResult(rank=1, score=1.0, chunk=chunks[1])]

    assert add_enumerated_list_companions(anchors=anchors, all_chunks=chunks) == anchors


def test_adds_including_parent_and_circled_siblings_but_stops_at_outer_item() -> None:
    chunks = [
        _chunk(0, "B4", "（1）全国知名专家的具体范围包括："),
        _chunk(1, "B5", "①国家级人才。"),
        _chunk(2, "B6", "②教授二级岗以上人员。"),
        _chunk(3, "B7", "③其他知名专家。"),
        _chunk(4, "B8", "（2）正高级人员按另一档执行。"),
    ]
    anchors = [SearchResult(rank=1, score=1.0, chunk=chunks[2])]

    expanded = add_enumerated_list_companions(anchors=anchors, all_chunks=chunks)

    assert [result.chunk.chunk_id for result in expanded] == [
        "DOC-B6",
        "DOC-B4",
        "DOC-B5",
        "DOC-B7",
    ]
