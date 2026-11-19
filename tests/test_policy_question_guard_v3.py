from app.services.policy_question_guard_v3 import (
    EvidenceFirstPolicyQuestionGuard,
    is_historical_to_later_scope_question,
)


def test_mixed_historical_fact_and_later_scope_reaches_retrieval() -> None:
    question = (
        "只凭2022年差旅办法中关于公务卡的例外，能否确认2026年最新的"
        "公务机票免购情形仍然只有这三类？"
    )

    assert is_historical_to_later_scope_question(question)
    assert EvidenceFirstPolicyQuestionGuard().evaluate(question) is None


def test_unbounded_latest_question_still_fails_before_retrieval() -> None:
    decision = EvidenceFirstPolicyQuestionGuard().evaluate(
        "目前现行的差旅费规定仍然有效吗？"
    )

    assert decision is not None
    assert decision.reason_code == "unverified_current_version_scope"


def test_single_year_latest_claim_does_not_bypass_guard() -> None:
    decision = EvidenceFirstPolicyQuestionGuard().evaluate(
        "能否确认2026年最新公务机票例外仍然只有三类？"
    )

    assert decision is not None
    assert decision.reason_code == "unverified_current_version_scope"

