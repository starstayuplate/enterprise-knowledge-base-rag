import pytest

from app.services.policy_question_guard import (
    PolicyQuestionGuard,
    build_policy_question_guard,
)


def test_lodging_amount_requires_city_personnel_and_funding() -> None:
    decision = PolicyQuestionGuard().evaluate("住宿费一天能报多少？")

    assert decision is not None
    assert decision.reason_code == "missing_user_applicability_conditions"
    assert decision.missing_fields == (
        "出差城市",
        "人员岗位或职级",
        "经费类别",
    )
    assert "请补充" in decision.detail


def test_lodging_amount_only_requests_the_still_missing_field() -> None:
    decision = PolicyQuestionGuard().evaluate(
        "其他人员去武汉出差，住宿费标准是多少？"
    )

    assert decision is not None
    assert decision.missing_fields == ("经费类别",)


def test_scope_institution_name_is_not_mistaken_for_destination_city() -> None:
    decision = PolicyQuestionGuard().evaluate(
        "中山大学四级以上专业技术岗位人员出差，住宿费每天最高能报多少元？"
    )

    assert decision is not None
    assert decision.missing_fields == ("出差城市", "经费类别")


def test_complete_lodging_question_passes_the_guard() -> None:
    decision = PolicyQuestionGuard().evaluate(
        "其他人员使用竞争性科研经费去武汉出差，住宿费标准是多少？"
    )

    assert decision is None


def test_transport_class_requires_personnel_and_funding() -> None:
    decision = PolicyQuestionGuard().evaluate("乘高铁可以坐什么席别？")

    assert decision is not None
    assert decision.missing_fields == ("人员岗位或职级", "经费类别")


def test_complete_transport_question_passes_the_guard() -> None:
    decision = PolicyQuestionGuard().evaluate(
        "副教授使用其他经费乘高铁，可以坐什么席别？"
    )

    assert decision is None


@pytest.mark.parametrize(
    "question",
    [
        "最新的住宿费标准是多少？",
        "截至2026年10月，现行差旅费办法是否仍有效？",
        "学校现在执行的报销规定是什么？",
    ],
)
def test_unverified_latest_scope_fails_closed(question: str) -> None:
    decision = PolicyQuestionGuard().evaluate(question)

    assert decision is not None
    assert decision.reason_code == "unverified_current_version_scope"
    assert "无法确认" in decision.detail


def test_corpus_bounded_question_is_not_misrepresented_as_current() -> None:
    decision = PolicyQuestionGuard().evaluate(
        "按本次采集的资料，现有住宿费标准表包含哪些城市？"
    )

    assert decision is None


def test_historical_comparison_is_not_blocked_as_a_latest_claim() -> None:
    decision = PolicyQuestionGuard().evaluate(
        "请比较2022年办法和2023年指引的报批范围。"
    )

    assert decision is None


def test_lodging_allocation_comparison_does_not_request_personnel() -> None:
    decision = PolicyQuestionGuard().evaluate(
        "2022年办法和2023年指引的住宿额度调剂有什么差异？是否可跨人员调剂？"
    )

    assert decision is None


def test_vague_reimbursement_question_requests_applicability_fields() -> None:
    decision = PolicyQuestionGuard().evaluate("那我这个能报多少？")

    assert decision is not None
    assert decision.reason_code == "missing_user_applicability_conditions"
    assert decision.missing_fields == (
        "具体费用类型",
        "人员岗位或身份",
        "经费类别",
        "目的地及相关业务条件",
    )


def test_public_airfare_exception_requests_eligibility_fields() -> None:
    decision = PolicyQuestionGuard().evaluate("我这次出差能不能不购买公务机票？")

    assert decision is not None
    assert decision.missing_fields == (
        "购票渠道",
        "人员身份及公务卡资格",
        "是否符合规定的其他例外",
    )


def test_other_institution_fails_with_scope_reason_before_amount_fields() -> None:
    decision = PolicyQuestionGuard().evaluate(
        "请确定华南理工大学副教授去北京出差的住宿上限。"
    )

    assert decision is not None
    assert decision.reason_code == "institution_outside_corpus_scope"
    assert "华南理工大学" in decision.detail


def test_scope_institution_with_prefix_is_not_treated_as_external() -> None:
    decision = PolicyQuestionGuard().evaluate(
        "按本次采集的中山大学FAQ，学生出差应执行什么标准？"
    )

    assert decision is None


def test_historical_text_cannot_prove_later_current_rule() -> None:
    decision = PolicyQuestionGuard().evaluate(
        "只凭本次采集的2022年办法，能否断言2026年10月仍一定适用？"
    )

    assert decision is not None
    assert decision.reason_code == "unverified_current_version_scope"


def test_guard_factory_is_opt_in() -> None:
    assert build_policy_question_guard("disabled") is None
    assert isinstance(build_policy_question_guard("v4_candidate"), PolicyQuestionGuard)
    with pytest.raises(ValueError, match="RAG_QUESTION_GUARD_MODE"):
        build_policy_question_guard("unknown")
