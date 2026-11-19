from app.generation.article_locator_relation_candidate import resolve_locator
from app.generation.article_locator_relation_candidate_v2 import (
    ARTICLE_LOCATOR_RELATION_V2_VERSION,
    ArticleLocatorRelationCandidateGeneratorV2,
    resolve_locator_v2,
)
from app.models.chunk import ChunkRecord
from app.models.retrieval import SearchResult


class NoCallClient:
    async def generate(self, messages):
        raise AssertionError("确定性条号题不应调用模型")


def _finish(operation):
    try:
        operation.send(None)
    except StopIteration as completed:
        return completed.value
    finally:
        operation.close()
    raise AssertionError("测试协程不应挂起")


def _meal_and_transport_results() -> list[SearchResult]:
    rows = [
        (
            "第十八条由对方单位承担伙食费用的，出差人员不得重复领取伙食补助费；"
            "除早餐外，每正餐按40元标准交纳。"
        ),
        (
            "第二十条由对方单位承担市内交通费用的，出差人员不得重复领取市内"
            "交通费；市内交通费按每人每天40元包干使用。"
        ),
    ]
    return [
        SearchResult(
            rank=index + 1,
            score=1.0 - index / 10,
            chunk=ChunkRecord(
                chunk_id=f"SYSU-002-{index}",
                document_id="SYSU-002",
                source_filename="SYSU-002.md",
                page_number=None,
                title="中山大学差旅费管理办法（2022）",
                text=(
                    "标题路径：中山大学差旅费管理办法（2022）\n" + text
                ),
                chunk_index=index,
                token_count=40,
                chunk_strategy="structure_first_v1",
            ),
        )
        for index, text in enumerate(rows)
    ]


def test_candidate_09_uses_business_anchor_to_separate_same_amount_rules() -> None:
    question = (
        "在2022年《中山大学差旅费管理办法》中，对方承担伙食后不得重复领取"
        "补助并按每正餐40元核减的规定，位于第几条？"
    )
    results = _meal_and_transport_results()

    assert ARTICLE_LOCATOR_RELATION_V2_VERSION.endswith("candidate-09")
    assert resolve_locator(question, results) is None
    resolution = resolve_locator_v2(question, results)
    assert resolution is not None
    assert resolution.clause.article == "第十八条"
    assert resolution.margin >= 0.35

    generated = _finish(
        ArticleLocatorRelationCandidateGeneratorV2(NoCallClient()).generate(
            question, results
        )
    )
    assert generated.status == "answered"
    assert "第十八条" in generated.answer


def test_candidate_09_still_refuses_when_business_anchor_is_missing() -> None:
    question = (
        "在2022年《中山大学差旅费管理办法》中，对方单位承担费用后不得重复"
        "领取补助且标准为40元的规定，位于第几条？"
    )

    assert resolve_locator_v2(question, _meal_and_transport_results()) is None

