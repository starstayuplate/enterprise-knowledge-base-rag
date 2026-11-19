"""Opt-in V4 candidate for explicit multi-question answer coverage.

The candidate does not try to judge semantic correctness with keyword
similarity.  It gives every *explicitly detected* question point a stable
number, asks the model to answer with the same markers, and fails closed when
an ``answered`` payload omits a marker.  The ordinary generation schema and
evidence validation remain unchanged.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Protocol

from app.generation.generator import (
    REFUSAL_MESSAGE,
    RAGGenerator,
    parse_model_payload,
)
from app.generation.scoped_rule_candidate import apply_candidate_prompt
from app.models.generation import GenerationResult, ModelGenerationPayload
from app.models.retrieval import SearchResult
from app.retrieval.question_decomposer import TooManyExplicitSubqueriesError


CANDIDATE_VERSION = "explicit-question-coverage-v4-candidate-01"
MAX_EXPLICIT_ANSWER_POINTS = 18

_SEGMENT_PATTERN = re.compile(r"([^？?；;。]+)([？?；;。]+|$)")
_CLAUSE_BOUNDARY = re.compile(r"[，,]+")
_QUESTION_MARKERS = (
    "多少",
    "什么",
    "哪些",
    "如何",
    "怎么",
    "是否",
    "能否",
    "谁",
    "多久",
    "为什么",
    "吗",
    "几",
)
_ANSWER_POINT_MARKER = re.compile(r"【问点\s*(\d+)】")
_SUBSTANTIVE_TEXT = re.compile(r"[A-Za-z0-9\u4e00-\u9fff]")


class MessageClient(Protocol):
    async def generate(self, messages: list[dict[str, str]]) -> str: ...


@dataclass(frozen=True, slots=True)
class ExplicitAnswerPlan:
    points: tuple[str, ...]

    def render(self) -> str:
        return "\n".join(
            f"{index}. {point}"
            for index, point in enumerate(self.points, start=1)
        )


def _looks_like_question(text: str) -> bool:
    return any(marker in text for marker in _QUESTION_MARKERS)


def extract_explicit_question_points(question: str) -> tuple[str, ...]:
    """Extract only question points that are explicit in the user text.

    A sentence ending in a question mark is a point even when it uses the
    colloquial final particle ``吗`` instead of a wh-word.  Comma-separated
    clauses are split only when at least two clauses independently look like
    questions.  Hidden or implied business fields are deliberately not
    invented here.
    """
    clean = question.strip()
    if not clean:
        raise ValueError("问题不能为空")

    candidates: list[str] = []
    for match in _SEGMENT_PATTERN.finditer(clean):
        segment = match.group(1).strip()
        boundary = match.group(2)
        if not segment:
            continue
        clauses = [
            clause.strip()
            for clause in _CLAUSE_BOUNDARY.split(segment)
            if clause.strip()
        ]
        question_clauses = [
            clause for clause in clauses if _looks_like_question(clause)
        ]
        if len(question_clauses) >= 2:
            candidates.extend(question_clauses)
        elif "？" in boundary or "?" in boundary or _looks_like_question(segment):
            candidates.append(segment)

    unique: list[str] = []
    seen: set[str] = set()
    for candidate in candidates:
        normalized = candidate.strip().rstrip("？?；;。").strip()
        if len(normalized) < 2 or normalized in seen:
            continue
        seen.add(normalized)
        unique.append(normalized)
    return tuple(unique)


def build_explicit_answer_plan(question: str) -> ExplicitAnswerPlan | None:
    points = extract_explicit_question_points(question)
    if len(points) > MAX_EXPLICIT_ANSWER_POINTS:
        raise TooManyExplicitSubqueriesError(
            detected_count=len(points),
            supported_count=MAX_EXPLICIT_ANSWER_POINTS,
        )
    if len(points) < 2:
        return None
    return ExplicitAnswerPlan(points=points)


def apply_explicit_answer_plan(
    messages: list[dict[str, str]],
    plan: ExplicitAnswerPlan | None,
) -> list[dict[str, str]]:
    """Apply the current scoped prompt plus the opt-in answer-plan contract."""
    copied = apply_candidate_prompt(messages)
    if plan is None:
        return copied
    if copied[-1].get("role") != "user":
        raise ValueError("逐问点候选要求最后一条消息为user")
    copied[-1]["content"] += (
        "\n\n<explicit_answer_plan>\n"
        f"{plan.render()}\n"
        "</explicit_answer_plan>\n"
        "若status为answered，answer必须逐项回答上面的全部问点，"
        "并在每项开头原样使用【问点1】、【问点2】等对应标记。"
        "不得只写标记而不给出该项结论。内部检查过程不要输出。"
    )
    return copied


def guard_explicit_question_coverage(
    payload: ModelGenerationPayload,
    plan: ExplicitAnswerPlan | None,
) -> ModelGenerationPayload:
    """Fail closed when an answered payload omits an explicit point marker.

    Marker completeness proves only that every planned slot was emitted.  It
    does not prove that the text under a marker is factually correct or that
    the cited evidence supports it.
    """
    if plan is None or payload.status != "answered" or payload.answer is None:
        return payload

    expected = set(range(1, len(plan.points) + 1))
    markers = list(_ANSWER_POINT_MARKER.finditer(payload.answer))
    observed_order = [int(marker.group(1)) for marker in markers]
    observed = set(observed_order)
    point_bodies: dict[int, list[str]] = {}
    for position, marker in enumerate(markers):
        end = markers[position + 1].start() if position + 1 < len(markers) else len(payload.answer)
        point_bodies.setdefault(int(marker.group(1)), []).append(
            payload.answer[marker.end():end].strip()
        )

    empty = sorted(
        index
        for index in expected
        if index in point_bodies
        and not any(_SUBSTANTIVE_TEXT.search(body) for body in point_bodies[index])
    )
    unexpected = sorted(observed - expected)
    duplicated = sorted(
        index for index, bodies in point_bodies.items() if len(bodies) > 1
    )
    if observed == expected and not empty and not unexpected and not duplicated:
        return payload

    missing = sorted(expected - observed)
    problems: list[str] = []
    if missing:
        problems.append("缺少问点" + "、".join(str(index) for index in missing))
    if empty:
        problems.append("问点内容为空" + "、".join(str(index) for index in empty))
    if unexpected:
        problems.append("出现越界问点" + "、".join(str(index) for index in unexpected))
    if duplicated:
        problems.append("重复问点" + "、".join(str(index) for index in duplicated))
    return ModelGenerationPayload(
        status="refused",
        answer=None,
        detail=(
            f"{REFUSAL_MESSAGE}"
            f"模型未逐项完成明确问点：{'；'.join(problems)}。"
            "请拆分问题后重试，或由系统重新生成完整回答。"
        ),
        citation_ranks=[],
    )


class _CoverageClient:
    def __init__(
        self,
        transport: MessageClient,
        plan: ExplicitAnswerPlan | None,
    ) -> None:
        self._transport = transport
        self._plan = plan

    async def generate(self, messages: list[dict[str, str]]) -> str:
        candidate_messages = apply_explicit_answer_plan(messages, self._plan)
        raw = await self._transport.generate(messages=candidate_messages)
        try:
            payload = parse_model_payload(raw)
        except ValueError:
            # Preserve the base generator's established ModelOutputError path.
            return raw
        guarded = guard_explicit_question_coverage(payload, self._plan)
        return guarded.model_dump_json()


class ExplicitQuestionCoverageCandidateGenerator:
    """Current scoped generator plus an explicit-question coverage contract."""

    version = CANDIDATE_VERSION

    def __init__(self, client: MessageClient) -> None:
        self._client = client

    async def generate(
        self,
        question: str,
        results: list[SearchResult],
    ) -> GenerationResult:
        plan = build_explicit_answer_plan(question)
        generator = RAGGenerator(_CoverageClient(self._client, plan))  # type: ignore[arg-type]
        return await generator.generate(question=question, results=results)
