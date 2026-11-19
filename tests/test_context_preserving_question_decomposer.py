import pytest

from app.retrieval.context_preserving_question_decomposer import (
    decompose_question_with_context_budget,
)
from app.retrieval.question_decomposer import TooManyExplicitSubqueriesError


def test_supplemental_queries_keep_shared_identity_funding_and_transport():
    question = (
        "学校邀请一名国务院学科评议组成员赴北京，并使用竞争性科研经费承担飞机票。"
        "该人员对照哪个档位，可乘坐什么舱位？"
    )

    queries = decompose_question_with_context_budget(question)

    assert queries[0] == question.rstrip("？")
    assert queries[1] == (
        "学校邀请一名国务院学科评议组成员赴北京，并使用竞争性科研经费承担飞机票。"
        "该人员对照哪个档位"
    )
    assert queries[2] == (
        "学校邀请一名国务院学科评议组成员赴北京，并使用竞争性科研经费承担飞机票。"
        "可乘坐什么舱位"
    )


def test_single_sentence_clauses_keep_non_question_qualifier():
    queries = decompose_question_with_context_budget(
        "使用其他经费，广州住宿标准是多少，深圳住宿标准是多少？"
    )

    assert queries[1:] == [
        "使用其他经费。广州住宿标准是多少",
        "使用其他经费。深圳住宿标准是多少",
    ]


def test_contextual_decomposition_refuses_instead_of_truncating():
    question = "背景。" + "，".join(
        f"第{index}项是什么" for index in range(1, 5)
    )

    with pytest.raises(TooManyExplicitSubqueriesError) as error:
        decompose_question_with_context_budget(
            question,
            max_explicit_subqueries=3,
        )

    assert error.value.detected_count == 4
