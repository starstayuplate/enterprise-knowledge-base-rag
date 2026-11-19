import json

import pytest

from app.generation.explicit_question_coverage import (
    ExplicitAnswerPlan,
    ExplicitQuestionCoverageCandidateGenerator,
    apply_explicit_answer_plan,
    build_explicit_answer_plan,
    extract_explicit_question_points,
    guard_explicit_question_coverage,
)
from app.generation.generator import build_messages
from app.models.chunk import ChunkRecord
from app.models.generation import ModelGenerationPayload
from app.models.retrieval import SearchResult
from app.retrieval.question_decomposer import TooManyExplicitSubqueriesError


def finish(operation):
    try:
        with pytest.raises(StopIteration) as completed:
            operation.send(None)
        return completed.value.value
    finally:
        operation.close()


class FakeClient:
    def __init__(self, payload: dict) -> None:
        self.payload = payload
        self.messages: list[list[dict[str, str]]] = []

    async def generate(self, messages: list[dict[str, str]]) -> str:
        self.messages.append(messages)
        return json.dumps(self.payload, ensure_ascii=False)


def evidence() -> list[SearchResult]:
    return [
        SearchResult(
            rank=1,
            score=0.9,
            chunk=ChunkRecord(
                chunk_id="fixture-B001-part-00",
                document_id="fixture",
                source_filename="fixture.md",
                page_number=None,
                title="示例制度",
                text="住宿上限为500元；报销需要住宿发票。",
                chunk_index=0,
                token_count=18,
            ),
        )
    ]


def test_extracts_every_explicit_question_sentence_including_ma_particle() -> None:
    question = "住宿上限是多少？这张发票能直接报销吗？还需要什么材料？"

    assert extract_explicit_question_points(question) == (
        "住宿上限是多少",
        "这张发票能直接报销吗",
        "还需要什么材料",
    )


def test_splits_multiple_question_clauses_inside_one_sentence() -> None:
    question = "请说明住宿标准是多少，需要什么发票，谁负责审批？"

    assert extract_explicit_question_points(question) == (
        "请说明住宿标准是多少",
        "需要什么发票",
        "谁负责审批",
    )


def test_single_explicit_question_does_not_create_a_multi_point_plan() -> None:
    assert build_explicit_answer_plan("其他人员的住宿费标准是多少？") is None


def test_plan_rejects_more_than_the_bounded_number_of_points() -> None:
    question = "".join(f"第{index}项需要什么材料？" for index in range(1, 20))

    with pytest.raises(TooManyExplicitSubqueriesError) as caught:
        build_explicit_answer_plan(question)

    assert caught.value.detected_count == 19
    assert caught.value.supported_count == 18


def test_candidate_message_contains_numbered_plan_and_output_contract() -> None:
    plan = ExplicitAnswerPlan(points=("标准是多少", "需要什么材料"))
    messages = apply_explicit_answer_plan(
        build_messages("标准是多少？需要什么材料？", "示例证据"),
        plan,
    )

    assert "适用场景、原文规范用词" in messages[0]["content"]
    assert "1. 标准是多少" in messages[-1]["content"]
    assert "2. 需要什么材料" in messages[-1]["content"]
    assert "【问点1】、【问点2】" in messages[-1]["content"]


def test_guard_keeps_answer_when_every_point_marker_is_present() -> None:
    payload = ModelGenerationPayload(
        status="answered",
        answer="【问点1】500元。【问点2】需要住宿发票。",
        detail=None,
        citation_ranks=[1],
    )
    plan = ExplicitAnswerPlan(points=("标准", "材料"))

    assert guard_explicit_question_coverage(payload, plan) == payload


def test_guard_fails_closed_when_one_explicit_point_is_missing() -> None:
    payload = ModelGenerationPayload(
        status="answered",
        answer="【问点1】500元。",
        detail=None,
        citation_ranks=[1],
    )
    plan = ExplicitAnswerPlan(points=("标准", "材料"))

    guarded = guard_explicit_question_coverage(payload, plan)

    assert guarded.status == "refused"
    assert guarded.answer is None
    assert guarded.citation_ranks == []
    assert guarded.detail is not None
    assert "缺少问点2" in guarded.detail


@pytest.mark.parametrize(
    ("answer", "problem"),
    [
        ("【问点1】【问点2】需要发票。", "问点内容为空1"),
        ("【问点1】500元。【问点2】发票。【问点3】其他。", "出现越界问点3"),
        ("【问点1】500元。【问点1】仍为500元。【问点2】发票。", "重复问点1"),
    ],
)
def test_guard_rejects_empty_unexpected_or_duplicate_point_markers(
    answer: str,
    problem: str,
) -> None:
    payload = ModelGenerationPayload(
        status="answered",
        answer=answer,
        detail=None,
        citation_ranks=[1],
    )
    plan = ExplicitAnswerPlan(points=("标准", "材料"))

    guarded = guard_explicit_question_coverage(payload, plan)

    assert guarded.status == "refused"
    assert guarded.detail is not None
    assert problem in guarded.detail


def test_candidate_generator_returns_answer_when_all_markers_are_present() -> None:
    client = FakeClient(
        {
            "status": "answered",
            "answer": "【问点1】500元。【问点2】需要住宿发票。",
            "detail": None,
            "citation_ranks": [1],
        }
    )
    generator = ExplicitQuestionCoverageCandidateGenerator(client)

    result = finish(
        generator.generate("住宿上限是多少？需要什么材料？", evidence())
    )

    assert result.status == "answered"
    assert result.answer == "【问点1】500元。【问点2】需要住宿发票。[来源 1]"
    assert len(result.citations) == 1
    assert len(client.messages) == 1
    assert "<explicit_answer_plan>" in client.messages[0][-1]["content"]


def test_candidate_generator_refuses_incomplete_answer_without_second_call() -> None:
    client = FakeClient(
        {
            "status": "answered",
            "answer": "【问点1】500元。",
            "detail": None,
            "citation_ranks": [1],
        }
    )
    generator = ExplicitQuestionCoverageCandidateGenerator(client)

    result = finish(
        generator.generate("住宿上限是多少？需要什么材料？", evidence())
    )

    assert result.status == "refused"
    assert result.answer is None
    assert result.citations == []
    assert result.detail is not None
    assert "缺少问点2" in result.detail
    assert len(client.messages) == 1
