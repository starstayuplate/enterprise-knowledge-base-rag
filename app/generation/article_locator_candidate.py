"""Opt-in guard against unnecessary hallucinated article locators."""

from __future__ import annotations

import re

from app.generation.generator import RAGGenerator
from app.generation.scoped_rule_candidate import MessageClient, apply_candidate_prompt
from app.models.generation import GenerationResult
from app.models.retrieval import SearchResult


ARTICLE_LOCATOR_CANDIDATE_VERSION = (
    "article-locator-safe-generation-v4-candidate-01"
)
ARTICLE_LOCATOR_PATTERN = re.compile(
    r"第[零〇一二三四五六七八九十百千\d]+条"
    r"(?:第?(?:[（(][零〇一二三四五六七八九十百千\d]+[）)]"
    r"|[零〇一二三四五六七八九十百千\d]+)项)?"
)
ITEM_LOCATOR_PATTERN = re.compile(
    r"第(?:[（(][零〇一二三四五六七八九十百千\d]+[）)]"
    r"|[零〇一二三四五六七八九十百千\d]+)项"
)
ARTICLE_LOCATOR_REQUEST_TERMS = (
    "第几条",
    "哪一条",
    "第几项",
    "哪一项",
    "条款编号",
    "条文编号",
    "条号",
    "条项编号",
    "项号",
)
ARTICLE_LOCATOR_PROMPT_RULE = (
    "22. 用户没有询问条款编号时，不要主动补充“第几条”或“第几项”；"
    "相邻条文可能同时出现在一个证据块中，擅自添加编号容易把规则对应错。"
    "用户明确询问编号时，只能逐字复制直接证据中与该规则对应的编号，不能猜测。"
)


def question_requests_article_locator(question: str) -> bool:
    return (
        bool(ARTICLE_LOCATOR_PATTERN.search(question))
        or bool(ITEM_LOCATOR_PATTERN.search(question))
        or any(term in question for term in ARTICLE_LOCATOR_REQUEST_TERMS)
    )


def remove_unrequested_article_locators(answer: str, question: str) -> str:
    """Remove only locator text; preserve the rule, amounts and citations."""
    if question_requests_article_locator(question):
        return answer
    cleaned = ARTICLE_LOCATOR_PATTERN.sub("", answer)
    cleaned = ITEM_LOCATOR_PATTERN.sub("", cleaned)
    cleaned = re.sub(r"《([^》]+)》\s+规定", r"《\1》规定", cleaned)
    return cleaned


def apply_article_locator_prompt(
    messages: list[dict[str, str]],
) -> list[dict[str, str]]:
    if (
        messages
        and messages[0].get("role") == "system"
        and ARTICLE_LOCATOR_PROMPT_RULE in messages[0].get("content", "")
    ):
        raise ValueError("条号安全规则不能重复追加")
    copied = apply_candidate_prompt(messages)
    copied[0]["content"] = (
        copied[0]["content"].rstrip() + "\n" + ARTICLE_LOCATOR_PROMPT_RULE
    )
    return copied


class _ArticleLocatorCandidateClient:
    def __init__(self, transport: MessageClient) -> None:
        self._transport = transport

    async def generate(self, messages: list[dict[str, str]]) -> str:
        return await self._transport.generate(
            messages=apply_article_locator_prompt(messages)
        )


class ArticleLocatorCandidateGenerator:
    """Use the scoped prompt and remove unrequested article locators."""

    def __init__(self, client: MessageClient) -> None:
        self._base = RAGGenerator(  # type: ignore[arg-type]
            _ArticleLocatorCandidateClient(client)
        )

    async def generate(
        self,
        question: str,
        results: list[SearchResult],
    ) -> GenerationResult:
        result = await self._base.generate(question, results)
        if result.status != "answered" or result.answer is None:
            return result
        answer = remove_unrequested_article_locators(result.answer, question)
        return result.model_copy(update={"answer": answer})
