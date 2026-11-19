"""Routing-safe refinement of the opt-in V4 policy question guard."""

from __future__ import annotations

import re

from app.generation.article_locator_relation_candidate import (
    YEAR_PATTERN,
    requested_locator_parts,
)
from app.services.policy_question_guard import GuardDecision, PolicyQuestionGuard


QUESTION_GUARD_V2_VERSION = "policy-question-guard-v4-candidate-02"

_EXPLICIT_PERSON_IDENTITY_PATTERN = re.compile(
    r"院士|校领导|校长助理|党政领导|党政管理人员|管理岗位|专业技术岗位|"
    r"正高级|副高级|正教授|副教授|教授|其他人员|学生|离退休人员|校外人员|"
    r"受邀人员|成员|负责人|司机|专家|教职工|工作人员|医务人员"
)

_SPECIFIC_LODGING_AMOUNT_PATTERN = re.compile(
    r"住宿(?:费)?(?:标准|限额|额度)?(?:分别)?(?:是|为)?多少|"
    r"住宿(?:费)?(?:能|可)报多少|住宿限额上浮|住宿费上浮"
)


def _clarification(missing_fields: tuple[str, ...]) -> GuardDecision:
    joined = "、".join(missing_fields)
    return GuardDecision(
        reason_code="missing_user_applicability_conditions",
        missing_fields=missing_fields,
        detail=(
            "根据现有信息还不能确定适用规则。"
            f"请补充：{joined}。补充后再进行检索。"
        ),
    )


def _is_general_lodging_rule_question(question: str) -> bool:
    return "住宿" in question and not _SPECIFIC_LODGING_AMOUNT_PATTERN.search(question)


def _is_explicit_year_locator(question: str) -> bool:
    article_requested, item_requested = requested_locator_parts(question)
    return bool(article_requested or item_requested) and bool(
        YEAR_PATTERN.search(question)
    )


class RoutingSafePolicyQuestionGuard:
    """Avoid blocking evidence lookup when the user already supplied an identity."""

    version = QUESTION_GUARD_V2_VERSION

    def __init__(self) -> None:
        self._base = PolicyQuestionGuard()

    def evaluate(self, question: str) -> GuardDecision | None:
        normalized = question.strip()
        if _is_explicit_year_locator(normalized):
            return None
        decision = self._base.evaluate(normalized)
        if decision is None:
            return None
        if (
            decision.reason_code == "missing_user_applicability_conditions"
            and _is_general_lodging_rule_question(normalized)
        ):
            return None
        if (
            decision.reason_code == "missing_user_applicability_conditions"
            and "人员岗位或职级" in decision.missing_fields
            and _EXPLICIT_PERSON_IDENTITY_PATTERN.search(normalized)
        ):
            remaining = tuple(
                field
                for field in decision.missing_fields
                if field != "人员岗位或职级"
            )
            return _clarification(remaining) if remaining else None
        return decision
