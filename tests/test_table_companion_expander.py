from app.models.chunk import ChunkRecord
from app.models.retrieval import SearchResult
from app.retrieval.table_companion_expander import add_requested_table_companions


def _row(index: int, block_id: str, classification: str, personnel: str) -> ChunkRecord:
    return ChunkRecord(
        chunk_id=f"SYSU-005-{block_id}",
        document_id="SYSU-005",
        source_filename="SYSU-005.md",
        page_number=None,
        title="交通表",
        text=(
            "标题路径：城市间交通费标准表\n"
            f"分类：{classification} | 人员岗位职级：{personnel} | 飞机：公务舱"
        ),
        chunk_index=index,
        token_count=20,
        source_block_ids=[block_id],
        heading_path=["交通表"],
    )


def test_adds_other_funding_row_for_same_personnel_and_table() -> None:
    competitive = _row(0, "B005", "使用竞争性科研经费出差", "四级以上专业技术岗位人员")
    other = _row(1, "B008", "使用其他经费出差", "四级以上专业技术岗位人员")
    unrelated = _row(2, "B009", "使用其他经费出差", "其他人员")
    anchors = [SearchResult(rank=1, score=1.0, chunk=competitive)]

    expanded = add_requested_table_companions(
        question="四级以上人员使用竞争性科研经费与使用其他经费分别可坐什么舱位？",
        anchors=anchors,
        all_chunks=[competitive, other, unrelated],
    )

    assert [result.chunk.chunk_id for result in expanded] == [
        competitive.chunk_id,
        other.chunk_id,
    ]


def test_does_not_expand_when_question_requests_only_one_funding_type() -> None:
    competitive = _row(0, "B005", "使用竞争性科研经费出差", "四级以上专业技术岗位人员")
    other = _row(1, "B008", "使用其他经费出差", "四级以上专业技术岗位人员")
    anchors = [SearchResult(rank=1, score=1.0, chunk=competitive)]

    expanded = add_requested_table_companions(
        question="四级以上人员使用竞争性科研经费可坐什么舱位？",
        anchors=anchors,
        all_chunks=[competitive, other],
    )

    assert expanded == anchors
