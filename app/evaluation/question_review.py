"""Unified verification state for Review development questions."""


def is_verified(question: dict) -> bool:
    """Read the single review flag; missing or non-boolean values are invalid."""
    review = question.get("review", {})
    if any(key in review for key in (
        "final_question_review_by_learner",
        "final_question_review_by_assistant",
        "reviewer",
        "status",
    )):
        raise ValueError("题目核验状态只使用review.verified")
    verified = review.get("verified")
    if not isinstance(verified, bool):
        raise ValueError("review.verified必须是布尔值")
    return verified


def select_single_turn_answered(questions: list[dict]) -> tuple[list[dict], list[dict]]:
    """Select verified, answerable single-turn development questions."""
    included = []
    excluded = []
    for question in questions:
        if not is_verified(question) or question.get("split") != "development":
            reason = "not_verified_development"
        elif question.get("history"):
            reason = "has_history_requires_multiturn_evaluation"
        elif question.get("expected_business_status") != "answered":
            reason = "non_answered_requires_status_evaluation"
        elif not question.get("required_evidence_groups") or any(
            not group.get("any_of") for group in question["required_evidence_groups"]
        ):
            raise ValueError(f"必需证据组为空：{question.get('question_id')}")
        else:
            included.append(question)
            continue
        excluded.append({"question_id": question.get("question_id"), "reason": reason})
    return included, excluded
