from app.services.policy_question_guard_v2 import RoutingSafePolicyQuestionGuard


def test_general_lodging_rule_is_not_mistaken_for_a_personal_amount_lookup():
    guard = RoutingSafePolicyQuestionGuard()

    decision = guard.evaluate(
        "仅按本次采集的2022年办法，因交通延误产生额外住宿费用时，"
        "需要怎样说明，报销仍受什么上限约束？"
    )

    assert decision is None


def test_explicit_nonstandard_identity_is_left_for_evidence_mapping():
    guard = RoutingSafePolicyQuestionGuard()

    assert guard.evaluate(
        "使用竞争性科研经费，现任国务院学科评议组成员乘飞机可坐什么舱位？"
    ) is None
    assert guard.evaluate(
        "使用其他经费，社会化租车司机在深圳住宿的标准是多少？"
    ) is None


def test_explicit_year_locator_does_not_treat_clause_wording_as_latest_request():
    guard = RoutingSafePolicyQuestionGuard()

    decision = guard.evaluate(
        "在2022年《中山大学野外考察差旅费管理细则》中，"
        "现行规定未明确的特殊开支一事一批位于第几条？"
    )

    assert decision is None


def test_genuinely_missing_lodging_dimensions_still_require_clarification():
    guard = RoutingSafePolicyQuestionGuard()

    decision = guard.evaluate("住宿费标准是多少？")

    assert decision is not None
    assert decision.reason_code == "missing_user_applicability_conditions"
    assert decision.missing_fields == (
        "出差城市",
        "人员岗位或职级",
        "经费类别",
    )


def test_unresolved_latest_scope_still_fails_closed():
    guard = RoutingSafePolicyQuestionGuard()

    decision = guard.evaluate("目前现行的差旅费规定仍然有效吗？")

    assert decision is not None
    assert decision.reason_code == "unverified_current_version_scope"
