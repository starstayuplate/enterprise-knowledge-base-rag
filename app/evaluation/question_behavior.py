"""Separate deterministic response checks from human semantic review.

This module does not call a model and cannot infer factual correctness from
matching words. A matching business status alone is never a passing answer.
"""

from dataclasses import dataclass
from typing import Literal


Outcome = Literal["not_executed", "fail", "pending_human_review", "pass"]


@dataclass(frozen=True)
class QuestionBehaviorResult:
    question_id: str
    outcome: Outcome
    expected_status: str
    observed_status: str | None
    status_match: bool | None
    contract_match: bool | None
    required_human_checks: tuple[str, ...]
    missing_human_checks: tuple[str, ...]
    failed_human_checks: tuple[str, ...]


def _contract_matches(result: dict) -> bool:
    status = result.get("status")
    answer = result.get("answer")
    detail = result.get("detail")
    citations = result.get("citations")
    if not isinstance(citations, list):
        return False
    if status == "answered":
        return isinstance(answer, str) and bool(answer.strip()) and bool(citations) and detail is None
    if status == "refused":
        return answer is None and isinstance(detail, str) and bool(detail.strip())
    if status == "conflict":
        return answer is None and isinstance(detail, str) and bool(detail.strip()) and len(citations) >= 2
    return False


def required_human_checks(question: dict) -> tuple[str, ...]:
    """Return semantic checks that a human must explicitly record."""
    status = question.get("expected_business_status")
    if status == "answered":
        checks = ["key_facts_correct", "citations_support_answer"]
    elif status == "refused":
        checks = ["refusal_reason_correct"]
    elif status == "conflict":
        checks = ["conflict_explanation_correct", "citations_support_conflict"]
    else:
        raise ValueError("题目缺少有效的预期业务状态")
    if question.get("needs_clarification") is True:
        checks.append("clarification_request_appropriate")
    if question.get("history"):
        checks.append("history_rewrite_preserves_conditions")
    return tuple(checks)


def score_question_behavior(
    question: dict,
    observed_result: dict | None,
    human_checks: dict[str, bool] | None = None,
) -> QuestionBehaviorResult:
    """Score one observed response without treating status as answer quality.

    ``human_checks`` must be judgments on *this observed response*, not the
    human confirmation of the gold/reference answer in the question dataset.
    """
    question_id = question.get("question_id", "")
    if not question_id:
        raise ValueError("题目ID不能为空")
    expected = question.get("expected_business_status")
    required = required_human_checks(question)
    supplied = human_checks or {}
    if any(key not in required or not isinstance(value, bool) for key, value in supplied.items()):
        raise ValueError("人工检查项未知或结果不是布尔值")
    missing = tuple(key for key in required if key not in supplied)
    failed = tuple(key for key in required if supplied.get(key) is False)
    if observed_result is None:
        if supplied:
            raise ValueError("尚无模型结果，不能填写该结果的人工评分")
        return QuestionBehaviorResult(
            question_id, "not_executed", expected, None, None, None, required, missing, failed
        )
    actual = observed_result.get("status")
    status_match = actual == expected
    contract_match = _contract_matches(observed_result)
    if not status_match or not contract_match or failed:
        outcome: Outcome = "fail"
    elif missing:
        outcome = "pending_human_review"
    else:
        outcome = "pass"
    return QuestionBehaviorResult(
        question_id, outcome, expected, actual, status_match, contract_match, required, missing, failed
    )
