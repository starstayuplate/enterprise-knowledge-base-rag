"""Versioned online generation; historical runners keep the original generator."""

from typing import Protocol

from app.generation.article_locator_candidate import (
    ArticleLocatorCandidateGenerator,
)
from app.generation.article_locator_relation_candidate import (
    ArticleLocatorRelationCandidateGenerator,
)
from app.generation.explicit_question_coverage import (
    ExplicitQuestionCoverageCandidateGenerator,
)
from app.generation.generator import RAGGenerator
from app.generation.scoped_rule_candidate import MessageClient, apply_candidate_prompt
from app.models.generation import GenerationResult
from app.models.retrieval import SearchResult


DEFAULT_GENERATION_MODE = "scoped_rules"
SCOPED_GENERATION_VERSION = "scope-aware-generation-v1"
BASELINE_GENERATION_VERSION = "policy-conflict-baseline-generation-01"
TRAVEL_POLICY_GENERATION_MODE = "travel_policy"

TRAVEL_POLICY_RULES = """
22. 差旅住宿标准表如果列出若干具名城市并另设“其他”城市行，问题中的
   城市不在具名城市列表时，应在同一经费类别和人员类别内匹配“其他”行。
   这是表格定义的兜底分类，不是外部推断；不得要求兜底行逐字列出每个城市。
23. 问题未说明经费类别或人员类别，而证据已经覆盖这些类别的全部档次时，
   应分组列出全部档次并提示按实际类别选取，不得因没有唯一数字而拒答。
24. 用户概括询问某类费用的“标准和所需材料”时，应分别回答证据给出的
   计费维度、限额原则、票据必备字段和字段不足时的补充材料。缺少决定唯一
   金额的条件时，说明匹配方式即可，不得把已有制度要求整体拒答。
25. 正文使用制度名称或“相关制度证据”等自然语言说明来源，不得写“证据1”
   “证据1、2、3”等内部检索排名；引用编号只通过citation_ranks字段返回。
""".strip()

TRAVEL_POLICY_SELF_CHECK = """
<travel_policy_self_check>
1. 具名城市列表未包含问题城市且表内有“其他”行时，按“其他”行匹配。
2. 经费或人员类别未指定但证据包含全部档次时，列出全部档次而非拒答。
3. “标准和材料”类问题要分别覆盖限额规则与票据/补充材料。
</travel_policy_self_check>
""".strip()


class OnlineGenerator(Protocol):
    async def generate(
        self,
        question: str,
        results: list[SearchResult],
    ) -> GenerationResult: ...


class ScopeAwareMessageClient:
    """Apply the reviewed prompt only on the answer path, not query rewriting."""

    def __init__(self, transport: MessageClient) -> None:
        self._transport = transport

    async def generate(self, messages: list[dict[str, str]]) -> str:
        return await self._transport.generate(messages=apply_candidate_prompt(messages))


def apply_travel_policy_prompt(
    messages: list[dict[str, str]],
) -> list[dict[str, str]]:
    if not messages or messages[0].get("role") != "system":
        raise ValueError("差旅问答规则只能应用于生成消息")
    if messages[-1].get("role") != "user":
        raise ValueError("差旅问答规则缺少用户问题")
    copied = [dict(message) for message in messages]
    copied[0]["content"] = f"{copied[0]['content']}\n\n{TRAVEL_POLICY_RULES}"
    copied[-1]["content"] = (
        f"{copied[-1]['content']}\n\n{TRAVEL_POLICY_SELF_CHECK}"
    )
    return copied


class TravelPolicyMessageClient:
    def __init__(self, transport: MessageClient) -> None:
        self._transport = transport

    async def generate(self, messages: list[dict[str, str]]) -> str:
        scoped = apply_candidate_prompt(messages)
        return await self._transport.generate(
            messages=apply_travel_policy_prompt(scoped)
        )


def build_online_generator(
    client: MessageClient, *, mode: str = DEFAULT_GENERATION_MODE,
) -> OnlineGenerator:
    normalized = mode.strip().lower()
    if normalized == "baseline":
        return RAGGenerator(client)  # type: ignore[arg-type]
    if normalized == "scoped_rules":
        return RAGGenerator(ScopeAwareMessageClient(client))  # type: ignore[arg-type]
    if normalized == TRAVEL_POLICY_GENERATION_MODE:
        return RAGGenerator(TravelPolicyMessageClient(client))  # type: ignore[arg-type]
    if normalized == "v4_explicit_coverage":
        return ExplicitQuestionCoverageCandidateGenerator(client)
    if normalized == "v4_article_locator_safe":
        return ArticleLocatorCandidateGenerator(client)
    if normalized == "v4_article_locator_relation":
        return ArticleLocatorRelationCandidateGenerator(client)
    raise ValueError(
        "RAG_GENERATION_MODE必须为scoped_rules、travel_policy、baseline"
        "、v4_explicit_coverage、v4_article_locator_safe"
        "或v4_article_locator_relation"
    )
