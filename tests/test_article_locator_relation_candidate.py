import json

from app.generation.article_locator_relation_candidate import (
    ARTICLE_LOCATOR_RELATION_VERSION,
    ArticleLocatorRelationCandidateGenerator,
    extract_located_clauses,
    has_unresolved_relative_version,
    is_single_locator_question,
    resolve_locator,
)
from app.models.chunk import ChunkRecord
from app.models.retrieval import SearchResult


def _finish(operation):
    try:
        operation.send(None)
    except StopIteration as completed:
        return completed.value
    finally:
        operation.close()
    raise AssertionError("测试协程不应挂起")


class FakeClient:
    def __init__(self) -> None:
        self.messages = []

    async def generate(self, messages):
        self.messages.append(messages)
        return json.dumps(
            {
                "status": "answered",
                "answer": "模型普通回答。",
                "detail": None,
                "citation_ranks": [1],
            },
            ensure_ascii=False,
        )


def test_candidate_08_version_is_explicit() -> None:
    assert ARTICLE_LOCATOR_RELATION_VERSION == (
        "article-locator-relation-v4-candidate-08"
    )


def test_relative_version_without_year_is_unresolved() -> None:
    assert has_unresolved_relative_version("最新版《差旅费管理办法》位于第几条？")
    assert has_unresolved_relative_version("现行版《差旅费管理办法》位于第几条？")
    assert has_unresolved_relative_version("旧版《差旅费管理办法》位于第几条？")
    assert not has_unresolved_relative_version(
        "2022年旧版《差旅费管理办法》位于第几条？"
    )


def _results() -> list[SearchResult]:
    management = (
        "标题路径：中山大学差旅费管理办法（2022）\n"
        "第二十四条各类经费均不得报销与自驾车有关的租赁费、燃油费。\n\n"
        "标题路径：中山大学差旅费管理办法（2022）\n"
        "第二十五条确有必要选择社会化租赁车（船）的，按照以下规定报销：\n\n"
        "标题路径：中山大学差旅费管理办法（2022）\n"
        "（一）发票应注明车辆信息。\n\n"
        "标题路径：中山大学差旅费管理办法（2022）\n"
        "（二）单次行程租赁费用达到5000元以上的，须提供学校与出租方签订的合同。\n\n"
        "标题路径：中山大学差旅费管理办法（2022）\n"
        "第二十六条租车费按行程范围执行：\n"
        "（一）跨城租车属于城市间交通费。\n"
        "（二）同城租车属于市内交通费。"
    )
    distraction = (
        "标题路径：中山大学野外考察差旅费管理细则（2022）\n"
        "第十一条个人车辆租赁费用报销材料：\n"
        "（一）难以取得发票且单次行程费用不超过5000元的，可凭收据报销。"
    )
    return [
        SearchResult(
            rank=1,
            score=1.0,
            chunk=ChunkRecord(
                chunk_id="SYSU-002-context",
                document_id="SYSU-002",
                source_filename="SYSU-002.md",
                page_number=None,
                title="中山大学差旅费管理办法（2022）",
                text=management,
                chunk_index=0,
                token_count=120,
            ),
        ),
        SearchResult(
            rank=2,
            score=0.9,
            chunk=ChunkRecord(
                chunk_id="SYSU-003-context",
                document_id="SYSU-003",
                source_filename="SYSU-003.md",
                page_number=None,
                title="中山大学野外考察差旅费管理细则（2022）",
                text=distraction,
                chunk_index=0,
                token_count=50,
            ),
        ),
    ]


def test_parser_preserves_article_item_relationships() -> None:
    clauses = extract_located_clauses(_results())
    contract = next(clause for clause in clauses if "学校与出租方" in clause.text)
    same_city = next(clause for clause in clauses if "同城租车" in clause.text)

    assert (contract.article, contract.item) == ("第二十五条", "第（二）项")
    assert (same_city.article, same_city.item) == ("第二十六条", "第（二）项")


def test_parser_carries_article_across_contiguous_raw_chunks_and_cites_both() -> None:
    text_by_index = [
        "标题路径：办法\n第二十五条租车按照以下规定报销：",
        "标题路径：办法\n（一）发票应注明车辆信息。",
        "标题路径：办法\n（二）单次行程租赁费用达到5000元以上须提供合同。",
    ]
    results = [
        SearchResult(
            rank=index + 1,
            score=1.0,
            chunk=ChunkRecord(
                chunk_id=f"raw-{index}",
                document_id="DOC",
                source_filename="doc.md",
                page_number=None,
                title="办法",
                text=text,
                chunk_index=index,
                token_count=20,
                chunk_strategy="structure_first_v1",
            ),
        )
        for index, text in enumerate(text_by_index)
    ]
    clauses = extract_located_clauses(results)
    contract = next(clause for clause in clauses if "5000元以上" in clause.text)

    assert contract.article == "第二十五条"
    assert contract.item == "第（二）项"
    assert contract.article_evidence_rank == 1
    assert contract.evidence_rank == 3

    client = FakeClient()
    result = _finish(
        ArticleLocatorRelationCandidateGenerator(client).generate(
            "5000元以上须提供合同的要求位于第几条、第几项？",
            results,
        )
    )
    assert result.answer == "该要求位于第二十五条第（二）项。[来源 1][来源 3]"
    assert [citation.evidence_rank for citation in result.citations] == [1, 3]
    assert client.messages == []


def test_parser_does_not_carry_article_across_a_missing_chunk() -> None:
    results = [
        SearchResult(
            rank=1,
            score=1.0,
            chunk=ChunkRecord(
                chunk_id="raw-0",
                document_id="DOC",
                source_filename="doc.md",
                page_number=None,
                title="办法",
                text="第二十五条租车按照以下规定报销：",
                chunk_index=0,
                token_count=10,
                chunk_strategy="structure_first_v1",
            ),
        ),
        SearchResult(
            rank=2,
            score=0.9,
            chunk=ChunkRecord(
                chunk_id="raw-2",
                document_id="DOC",
                source_filename="doc.md",
                page_number=None,
                title="办法",
                text="（二）达到5000元以上须提供合同。",
                chunk_index=2,
                token_count=10,
                chunk_strategy="structure_first_v1",
            ),
        ),
    ]

    assert all(clause.item is None for clause in extract_located_clauses(results))


def test_resolver_uses_rule_relationship_not_any_locator_in_the_chunk() -> None:
    question = (
        "2022年《中山大学差旅费管理办法》中，单次行程租赁费用达到"
        "5000元以上须提供学校与出租方合同的要求，位于第几条、第几项？"
    )
    resolution = resolve_locator(question, _results())

    assert resolution is not None
    assert resolution.clause.document_id == "SYSU-002"
    assert resolution.clause.article == "第二十五条"
    assert resolution.clause.item == "第（二）项"


def test_explicit_single_locator_is_answered_without_model_call() -> None:
    client = FakeClient()
    generator = ArticleLocatorRelationCandidateGenerator(client)
    question = (
        "2022年《中山大学差旅费管理办法》中，单次行程租赁费用达到"
        "5000元以上须提供学校与出租方合同的要求，位于第几条、第几项？"
    )

    result = _finish(generator.generate(question, _results()))

    assert result.status == "answered"
    assert result.answer == "该要求位于第二十五条第（二）项。[来源 1]"
    assert result.citations[0].document_id == "SYSU-002"
    assert client.messages == []


def test_relative_version_without_year_refuses_even_if_fact_is_unique() -> None:
    client = FakeClient()
    generator = ArticleLocatorRelationCandidateGenerator(client)

    result = _finish(
        generator.generate(
            (
                "最新版《中山大学差旅费管理办法》中，5000元以上须提供"
                "合同的要求位于第几条、第几项？"
            ),
            _results(),
        )
    )

    assert result.status == "refused"
    assert result.answer is None
    assert "补充明确年份" in result.detail
    assert client.messages == []


def test_relative_version_with_explicit_year_can_be_resolved() -> None:
    client = FakeClient()
    generator = ArticleLocatorRelationCandidateGenerator(client)

    result = _finish(
        generator.generate(
            (
                "2022年旧版《中山大学差旅费管理办法》中，5000元以上须"
                "提供合同的要求位于第几条、第几项？"
            ),
            _results(),
        )
    )

    assert result.status == "answered"
    assert "第二十五条第（二）项" in result.answer
    assert client.messages == []


def test_ambiguous_locator_question_refuses_without_model_guessing() -> None:
    client = FakeClient()
    generator = ArticleLocatorRelationCandidateGenerator(client)

    result = _finish(
        generator.generate("租车规定位于第几条？", _results())
    )

    assert result.status == "refused"
    assert result.answer is None
    assert "无法从证据中唯一确定" in result.detail
    assert client.messages == []


def test_paraphrased_locator_ignores_book_title_and_request_boilerplate() -> None:
    client = FakeClient()
    generator = ArticleLocatorRelationCandidateGenerator(client)
    question = (
        "在2022年《中山大学差旅费管理办法》中，一次租车开支达到"
        "5000元以上时要交学校同出租方签署的合同。请定位该规定的"
        "第几条、第几项？"
    )

    result = _finish(generator.generate(question, _results()))

    assert result.status == "answered"
    assert "第二十五条第（二）项" in result.answer
    assert client.messages == []


def test_named_policy_without_complete_relation_does_not_use_another_policy() -> None:
    named_but_incomplete = SearchResult(
        rank=1,
        score=1.0,
        chunk=ChunkRecord(
            chunk_id="SYSU-002-item-only",
            document_id="SYSU-002",
            source_filename="SYSU-002.md",
            page_number=None,
            title="中山大学差旅费管理办法（2022）",
            text=(
                "标题路径：中山大学差旅费管理办法（2022）\n"
                "（二）单次行程租赁费用达到5000元以上须提供合同。"
            ),
            chunk_index=10,
            token_count=30,
            chunk_strategy="structure_first_v1",
        ),
    )
    other_policy_complete = _results()[1]
    client = FakeClient()

    result = _finish(
        ArticleLocatorRelationCandidateGenerator(client).generate(
            (
                "2022年《中山大学差旅费管理办法》中，5000元以上须提供"
                "合同的要求位于第几条、第几项？"
            ),
            [named_but_incomplete, other_policy_complete],
        )
    )

    assert result.status == "refused"
    assert result.answer is None
    assert client.messages == []


def test_article_only_question_does_not_require_an_item_in_the_answer() -> None:
    client = FakeClient()

    result = _finish(
        ArticleLocatorRelationCandidateGenerator(client).generate(
            (
                "2022年《中山大学差旅费管理办法》中，5000元以上须提供"
                "合同的要求位于第几条？"
            ),
            _results(),
        )
    )

    assert result.status == "answered"
    assert "第二十五条" in result.answer
    assert "第（二）项" not in result.answer
    assert client.messages == []


def test_non_locator_question_still_uses_candidate_01_fallback() -> None:
    client = FakeClient()
    generator = ArticleLocatorRelationCandidateGenerator(client)

    result = _finish(generator.generate("租车需要什么材料？", _results()))

    assert result.status == "answered"
    assert result.answer == "模型普通回答。[来源 1]"
    assert len(client.messages) == 1


def test_multi_point_question_does_not_get_silently_reduced_to_locator_only() -> None:
    question = "合同门槛是多少，同时位于第几条？"

    assert is_single_locator_question(question) is False
