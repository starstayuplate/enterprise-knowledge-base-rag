import json

from app.generation.article_locator_relation_candidate import (
    ArticleLocatorRelationCandidateGenerator,
)
from app.models.chunk import ChunkRecord
from app.models.retrieval import SearchResult
from app.retrieval.article_relation_retriever import (
    ARTICLE_RELATION_RETRIEVAL_VERSION,
    ArticleRelationRetriever,
    explicitly_named_document_ids,
)


def _finish(operation):
    try:
        operation.send(None)
    except StopIteration as completed:
        return completed.value
    finally:
        operation.close()
    raise AssertionError("测试协程不应挂起")


class BaseRetriever:
    def __init__(self, results: list[SearchResult]) -> None:
        self.results = results
        self.allowed_calls: list[set[str] | None] = []

    def retrieve(self, question, allowed_document_ids=None):
        self.allowed_calls.append(allowed_document_ids)
        selected = [
            result
            for result in self.results
            if allowed_document_ids is None
            or result.chunk.document_id in allowed_document_ids
        ]
        return [
            result.model_copy(update={"rank": rank})
            for rank, result in enumerate(selected, start=1)
        ]


class NoModelClient:
    def __init__(self) -> None:
        self.calls = 0

    async def generate(self, messages):
        self.calls += 1
        return json.dumps(
            {
                "status": "answered",
                "answer": "不应调用。",
                "detail": None,
                "citation_ranks": [1],
            },
            ensure_ascii=False,
        )


def _chunk(
    *,
    chunk_id: str,
    document_id: str,
    title: str,
    text: str,
    index: int,
    block_id: str,
) -> ChunkRecord:
    return ChunkRecord(
        chunk_id=chunk_id,
        document_id=document_id,
        source_filename=f"{document_id}.md",
        page_number=None,
        title=title,
        text=f"标题路径：{title}\n{text}",
        chunk_index=index,
        token_count=20,
        source_block_ids=[block_id],
        chunk_strategy="structure_first_v1",
    )


def _fixture():
    title = "中山大学差旅费管理办法（2022）"
    parent = _chunk(
        chunk_id="SYSU-002-B062-part-00",
        document_id="SYSU-002",
        title=title,
        text="第二十五条社会化租车按照以下规定报销：",
        index=0,
        block_id="B062",
    )
    filler = _chunk(
        chunk_id="SYSU-002-B063-part-00",
        document_id="SYSU-002",
        title=title,
        text="（一）发票应注明车辆信息。",
        index=1,
        block_id="B063",
    )
    item = _chunk(
        chunk_id="SYSU-002-B064-part-00",
        document_id="SYSU-002",
        title=title,
        text="（二）单次行程租赁费用达到5000元以上须提供合同。",
        index=2,
        block_id="B064",
    )
    other = _chunk(
        chunk_id="SYSU-003-B035-part-00",
        document_id="SYSU-003",
        title="中山大学野外考察差旅费管理细则（2022）",
        text="第十一条（一）不超过5000元时可凭收据报销。",
        index=0,
        block_id="B035",
    )
    base = BaseRetriever(
        [
            SearchResult(rank=1, score=1.0, chunk=item),
            SearchResult(rank=2, score=0.9, chunk=other),
        ]
    )
    return [parent, filler, item, other], base


def test_locator_wrapper_scopes_named_title_and_adds_parent_article() -> None:
    chunks, base = _fixture()
    wrapper = ArticleRelationRetriever(base_retriever=base, all_chunks=chunks)
    question = (
        "在2022年《中山大学差旅费管理办法》中，单次租车达到5000元以上"
        "需要合同。请定位第几条、第几项？"
    )

    results = wrapper.retrieve(question)

    assert base.allowed_calls == [{"SYSU-002"}]
    assert len(results) == 1
    assert results[0].chunk.source_block_ids == ["B062", "B064"]
    assert "第二十五条" in results[0].chunk.text
    assert "（二）" in results[0].chunk.text

    client = NoModelClient()
    generated = _finish(
        ArticleLocatorRelationCandidateGenerator(client).generate(
            question, results
        )
    )
    assert generated.status == "answered"
    assert "第二十五条第（二）项" in generated.answer
    assert client.calls == 0


def test_candidate_03_stops_unresolved_relative_version_before_base_retrieval():
    chunks, base = _fixture()
    wrapper = ArticleRelationRetriever(base_retriever=base, all_chunks=chunks)

    results = wrapper.retrieve(
        "最新版《中山大学差旅费管理办法》的合同要求在第几条、第几项？"
    )

    assert ARTICLE_RELATION_RETRIEVAL_VERSION == (
        "article-relation-retrieval-v4-candidate-03"
    )
    assert results == []
    assert base.allowed_calls == []


def test_locator_wrapper_never_expands_caller_allowed_documents() -> None:
    chunks, base = _fixture()
    wrapper = ArticleRelationRetriever(base_retriever=base, all_chunks=chunks)

    results = wrapper.retrieve(
        "《中山大学差旅费管理办法》中合同要求在第几条？",
        allowed_document_ids={"SYSU-003"},
    )

    assert base.allowed_calls == [set()]
    assert results == []


def test_non_locator_question_passes_through_without_title_scoping() -> None:
    chunks, base = _fixture()
    wrapper = ArticleRelationRetriever(base_retriever=base, all_chunks=chunks)

    results = wrapper.retrieve("《中山大学差旅费管理办法》中租车需要什么？")

    assert base.allowed_calls == [None]
    assert [result.chunk.chunk_id for result in results] == [
        "SYSU-002-B064-part-00",
        "SYSU-003-B035-part-00",
    ]


def test_explicit_year_selects_only_that_version_of_same_title() -> None:
    chunks = [
        _chunk(
            chunk_id="DOC-2022-B001",
            document_id="DOC-2022",
            title="差旅费管理办法（2022）",
            text="第一条旧版规则。",
            index=0,
            block_id="B001",
        ),
        _chunk(
            chunk_id="DOC-2025-B001",
            document_id="DOC-2025",
            title="差旅费管理办法（2025）",
            text="第二条新版规则。",
            index=0,
            block_id="B001",
        ),
    ]

    assert explicitly_named_document_ids(
        "2022年《差旅费管理办法》中的规则位于第几条？", chunks
    ) == {"DOC-2022"}
    assert explicitly_named_document_ids(
        "《差旅费管理办法》中的规则位于第几条？", chunks
    ) == {"DOC-2022", "DOC-2025"}


def test_parent_beyond_lookback_limit_is_not_force_attached() -> None:
    title = "差旅费管理办法（2022）"
    parent = _chunk(
        chunk_id="DOC-B001",
        document_id="DOC",
        title=title,
        text="第一条按照以下规定执行：",
        index=0,
        block_id="B001",
    )
    fillers = [
        _chunk(
            chunk_id=f"DOC-B{index + 1:03d}",
            document_id="DOC",
            title=title,
            text=f"普通说明{index}。",
            index=index,
            block_id=f"B{index + 1:03d}",
        )
        for index in range(1, 26)
    ]
    item = _chunk(
        chunk_id="DOC-B027",
        document_id="DOC",
        title=title,
        text="（一）超过5000元须提供合同。",
        index=26,
        block_id="B027",
    )
    base = BaseRetriever([SearchResult(rank=1, score=1.0, chunk=item)])
    wrapper = ArticleRelationRetriever(
        base_retriever=base,
        all_chunks=[parent, *fillers, item],
        max_parent_lookback=24,
    )

    results = wrapper.retrieve(
        "2022年《差旅费管理办法》中5000元合同要求在第几条、第几项？"
    )

    assert results[0].chunk.source_block_ids == ["B027"]
    assert "第一条" not in results[0].chunk.text
