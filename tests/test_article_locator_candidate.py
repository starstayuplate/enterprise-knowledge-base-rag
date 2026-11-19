import json

from app.generation.article_locator_candidate import (
    ARTICLE_LOCATOR_PROMPT_RULE,
    ArticleLocatorCandidateGenerator,
    apply_article_locator_prompt,
    remove_unrequested_article_locators,
)
from app.generation.generator import build_messages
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
    def __init__(self, answer: str) -> None:
        self.answer = answer
        self.messages = None

    async def generate(self, messages):
        self.messages = messages
        return json.dumps(
            {
                "status": "answered",
                "answer": self.answer,
                "detail": None,
                "citation_ranks": [1],
            },
            ensure_ascii=False,
        )


def _results() -> list[SearchResult]:
    text = (
        "第二十四条不得报销自驾车相关费用。\n"
        "第二十五条租车费用达到5000元以上须提供合同。"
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
                text=text,
                chunk_index=0,
                token_count=20,
            ),
        )
    ]


def test_removes_unrequested_article_and_item_locator_without_losing_rule() -> None:
    answer = (
        "《中山大学差旅费管理办法（2022）》第二十四条第（二）项规定，"
        "达到5000元以上须提供合同。"
    )

    cleaned = remove_unrequested_article_locators(
        answer,
        "2022办法的合同门槛是多少？",
    )

    assert "第二十四条" not in cleaned
    assert "第（二）项" not in cleaned
    assert "达到5000元以上须提供合同" in cleaned
    assert cleaned.startswith("《中山大学差旅费管理办法（2022）》规定")


def test_keeps_locator_when_question_explicitly_asks_for_it() -> None:
    answer = "合同要求位于第二十五条第（二）项。"

    assert remove_unrequested_article_locators(
        answer,
        "合同要求位于第几条？",
    ) == answer


def test_removes_standalone_item_locator_unless_question_asks_for_item() -> None:
    answer = "附件要求第4项规定，费用达到20000元需要合同。"

    assert remove_unrequested_article_locators(
        answer,
        "租车达到多少元需要合同？",
    ) == "附件要求规定，费用达到20000元需要合同。"
    assert remove_unrequested_article_locators(
        answer,
        "这项要求位于第几项？",
    ) == answer


def test_candidate_adds_prompt_rule_and_sanitizes_final_answer() -> None:
    client = FakeClient("第二十四条规定达到5000元以上须提供合同。")
    generator = ArticleLocatorCandidateGenerator(client)

    result = _finish(
        generator.generate("合同门槛是多少？", _results())
    )

    assert result.answer == "规定达到5000元以上须提供合同。[来源 1]"
    assert client.messages[0]["content"].count(ARTICLE_LOCATOR_PROMPT_RULE) == 1


def test_prompt_application_rejects_repeated_application() -> None:
    messages = apply_article_locator_prompt(build_messages("问题？", "证据。"))

    try:
        apply_article_locator_prompt(messages)
    except ValueError as error:
        assert "不能重复追加" in str(error)
    else:
        raise AssertionError("重复应用候选提示必须失败")
