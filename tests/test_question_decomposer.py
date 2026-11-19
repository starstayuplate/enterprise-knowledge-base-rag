import pytest

from app.retrieval.question_decomposer import (
    TooManyExplicitSubqueriesError,
    decompose_question,
    decompose_question_with_budget,
)


def test_keeps_original_and_splits_explicit_multi_part_question() -> None:
    question = (
        "境内陆地考察3天，其中2天同城租车，扣减后的包干上限是多少？"
        "包干报销需要什么审批文件，1500元租车费还需什么支付证明？"
    )

    queries = decompose_question(question, max_queries=4)

    assert queries[0] == question.rstrip("？")
    assert "扣减后的包干上限是多少" in queries[1]
    assert queries[2] == "包干报销需要什么审批文件"
    assert queries[3] == "1500元租车费还需什么支付证明"


def test_does_not_invent_subqueries_for_single_comparison_question() -> None:
    question = "使用竞争性科研经费与使用其他经费分别可乘坐什么舱位？"

    assert decompose_question(question) == [question.rstrip("？")]


def test_splits_two_requested_fields_that_share_one_subject() -> None:
    question = "住宿费的报销标准和必需材料是什么？"

    assert decompose_question(question) == [
        "住宿费的报销标准和必需材料是什么",
        "住宿费的报销标准是什么",
        "住宿费的必需材料是什么",
    ]


def test_default_budget_supports_five_explicit_subquestions() -> None:
    question = (
        "住宿限额是多少？"
        "报销需要什么发票？"
        "谁负责审批？"
        "能否使用现金？"
        "多久内提交材料？"
    )

    queries = decompose_question(question)

    assert queries == [
        question.rstrip("？"),
        "住宿限额是多少",
        "报销需要什么发票",
        "谁负责审批",
        "能否使用现金",
        "多久内提交材料",
    ]


def test_default_returns_every_detected_explicit_subquestion() -> None:
    question = (
        "住宿限额是多少？"
        "报销需要什么发票？"
        "谁负责审批？"
        "能否使用现金？"
        "多久内提交材料？"
        "如何办理归档？"
    )

    queries = decompose_question(question)

    assert len(queries) == 7
    assert queries[0] == question.rstrip("？")
    assert "多久内提交材料" in queries
    assert "如何办理归档" in queries


def test_optional_limit_remains_available_for_bounded_callers() -> None:
    question = "住宿限额是多少？需要什么发票？谁审批？能否现金支付？"

    queries = decompose_question(question, max_queries=3)

    assert queries == [
        question.rstrip("？"),
        "住宿限额是多少",
        "需要什么发票",
    ]


def test_rejects_empty_question_or_invalid_limit() -> None:
    with pytest.raises(ValueError, match="不能为空"):
        decompose_question(" ")
    with pytest.raises(ValueError, match="必须大于0"):
        decompose_question("什么材料？", max_queries=0)


def test_budget_error_reports_every_detected_question_part() -> None:
    question = "".join(
        f"第{index}项需要什么材料？"
        for index in range(1, 20)
    )

    with pytest.raises(TooManyExplicitSubqueriesError) as caught:
        decompose_question_with_budget(question)

    assert caught.value.detected_count == 19
    assert caught.value.supported_count == 18
    assert "请拆分为多个问题后重新提问" in str(caught.value)


def test_budget_accepts_every_question_part_at_the_boundary() -> None:
    question = "".join(
        f"第{index}项需要什么材料？"
        for index in range(1, 19)
    )

    queries = decompose_question_with_budget(question)

    assert len(queries) == 19
