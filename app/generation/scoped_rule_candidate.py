"""Opt-in Policy conflict experiment; does not modify the frozen or online generator.

Only system rule 21 changes. Evidence, user messages, model-call count, JSON
validation, arithmetic guards and citation handling are inherited unchanged.
"""

from __future__ import annotations

from typing import Protocol

from app.generation.generator import RAGGenerator, build_messages
from app.models.generation import GenerationResult
from app.models.retrieval import SearchResult


CANDIDATE_VERSION = "scope-aware-generation-candidate-01"
ORIGINAL_RULE = (
    "21. 证据采用“原则上不提倡或不允许，但满足条件时例外允许”的结构时，\n"
    "   回答必须同时保留一般立场和例外条件，不能只摘取例外写成无条件允许。"
)
CANDIDATE_RULE = (
    "21. 将每条规定的适用场景、原文规范用词、例外条件、凭证要求与来源保持对应。\n"
    "   不同适用范围的规定分开表述，不能把不同规范强度拼成同一句模糊结论。\n"
    "   一般规定与专项规定并存时，先依据证据明确的适用范围或转引关系确定本题适用条款；\n"
    "   不凭标题、日期或常识自行断定谁优先。必要时分别说明一般规定和本题专项要求。\n"
    "   保留每条适用规定自己的原词、限制和例外：不提倡不等于不得或禁止，反之亦然。\n"
    "   确需时的安全措施、审批、金额门槛及凭证附件等前提，只要原文要求就不能省略。\n"
    "   对不同活动或费用的允许、禁止分别作答，不能把一个场景的例外扩大到其他场景。\n"
    "   最终仍只输出既定四字段JSON，不增加分析字段，不展示内部检查过程。"
)


class MessageClient(Protocol):
    async def generate(self, messages: list[dict[str, str]]) -> str: ...


def apply_candidate_prompt(messages: list[dict[str, str]]) -> list[dict[str, str]]:
    if not messages or messages[0].get("role") != "system":
        raise ValueError("候选仅适用于冻结生成器的system消息")
    if messages[0]["content"].count(ORIGINAL_RULE) != 1:
        raise ValueError("基线规则21已变化，不能静默套用本候选")
    copied = [dict(message) for message in messages]
    copied[0]["content"] = copied[0]["content"].replace(ORIGINAL_RULE, CANDIDATE_RULE, 1)
    return copied


def build_candidate_messages(question: str, context: str) -> list[dict[str, str]]:
    return apply_candidate_prompt(build_messages(question, context))


class _CandidateClient:
    def __init__(self, transport: MessageClient) -> None:
        self._transport = transport

    async def generate(self, messages: list[dict[str, str]]) -> str:
        return await self._transport.generate(messages=apply_candidate_prompt(messages))


class ScopedRuleCandidateGenerator:
    def __init__(self, client: MessageClient) -> None:
        self._base = RAGGenerator(_CandidateClient(client))  # type: ignore[arg-type]

    async def generate(self, question: str, results: list[SearchResult]) -> GenerationResult:
        return await self._base.generate(question, results)
