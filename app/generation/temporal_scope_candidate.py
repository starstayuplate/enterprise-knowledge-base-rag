"""Generation prompt for historical facts versus a later target version."""

from __future__ import annotations

from app.generation.article_locator_candidate import (
    apply_article_locator_prompt,
    remove_unrequested_article_locators,
)
from app.generation.generator import RAGGenerator
from app.generation.scoped_rule_candidate import MessageClient
from app.models.generation import GenerationResult
from app.models.retrieval import SearchResult


TEMPORAL_SCOPE_GENERATION_VERSION = "temporal-scope-generation-v4-candidate-01"
TEMPORAL_SCOPE_RULE = (
    "23. 当问题要求用明确的历史年份资料判断更晚年份、最新或现行规则时，"
    "不得在检索前丢弃历史事实，也不得把历史事实外推为目标年份仍然有效。"
    "应在refused的detail中先写出历史证据能够直接支持的事实并引用，"
    "再明确说明现有证据不能确认目标年份，需核验目标日期适用的正式制度。"
    "如果问题没有指定当前版本，而答案只得到带明确年份的历史证据，"
    "必须在表述中保留该年份，不得静默写成现行规定。"
)


def apply_temporal_scope_prompt(
    messages: list[dict[str, str]],
) -> list[dict[str, str]]:
    if (
        messages
        and messages[0].get("role") == "system"
        and TEMPORAL_SCOPE_RULE in messages[0].get("content", "")
    ):
        raise ValueError("历史—目标版本规则不能重复追加")
    copied = apply_article_locator_prompt(messages)
    copied[0]["content"] = (
        copied[0]["content"].rstrip() + "\n" + TEMPORAL_SCOPE_RULE
    )
    return copied


class _TemporalScopeClient:
    def __init__(self, transport: MessageClient) -> None:
        self._transport = transport

    async def generate(self, messages: list[dict[str, str]]) -> str:
        return await self._transport.generate(
            messages=apply_temporal_scope_prompt(messages)
        )


class TemporalScopeCandidateGenerator:
    def __init__(self, client: MessageClient) -> None:
        self._base = RAGGenerator(_TemporalScopeClient(client))  # type: ignore[arg-type]

    async def generate(
        self,
        question: str,
        results: list[SearchResult],
    ) -> GenerationResult:
        result = await self._base.generate(question, results)
        if result.status != "answered" or result.answer is None:
            return result
        return result.model_copy(
            update={
                "answer": remove_unrequested_article_locators(
                    result.answer, question
                )
            }
        )

