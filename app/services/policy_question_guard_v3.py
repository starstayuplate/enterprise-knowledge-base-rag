"""Candidate-06 guard: retrieve known history before refusing extrapolation."""

from __future__ import annotations

import re

from app.services.policy_question_guard import GuardDecision
from app.services.policy_question_guard_v2 import RoutingSafePolicyQuestionGuard


QUESTION_GUARD_V3_VERSION = "policy-question-guard-v4-candidate-03"

_YEAR_PATTERN = re.compile(r"(?<!\d)((?:19|20)\d{2})年?(?!\d)")
_HISTORICAL_BASIS_PATTERN = re.compile(r"只凭|仅凭|依据|根据|按")
_TARGET_SCOPE_PATTERN = re.compile(r"最新|现行|仍然|仍|还|有效|执行|适用")
_EXPLICIT_LATEST_CONFIRMATION_PATTERN = re.compile(
    r"(?:能否|是否|可以|可否)?确认[^。！？]{0,80}(?:最新|现行|仍然|仍|还)"
)


def is_historical_to_later_scope_question(question: str) -> bool:
    years = [int(year) for year in _YEAR_PATTERN.findall(question)]
    return (
        len(years) >= 2
        and min(years) < max(years)
        and bool(_HISTORICAL_BASIS_PATTERN.search(question))
        and bool(_TARGET_SCOPE_PATTERN.search(question))
    )


class EvidenceFirstPolicyQuestionGuard:
    """Do not discard historical facts when only the later scope is unknown."""

    version = QUESTION_GUARD_V3_VERSION

    def __init__(self) -> None:
        self._base = RoutingSafePolicyQuestionGuard()

    def evaluate(self, question: str) -> GuardDecision | None:
        normalized = question.strip()
        decision = self._base.evaluate(normalized)
        if (
            decision is not None
            and decision.reason_code == "unverified_current_version_scope"
            and is_historical_to_later_scope_question(normalized)
        ):
            return None
        if (
            decision is None
            and _EXPLICIT_LATEST_CONFIRMATION_PATTERN.search(normalized)
            and not is_historical_to_later_scope_question(normalized)
        ):
            return GuardDecision(
                reason_code="unverified_current_version_scope",
                detail=(
                    "根据现有资料无法确认该问题所要求的最新或现行版本。"
                    "请提供目标日期对应的正式文件，或改为询问本次采集资料"
                    "中的具体规定。"
                ),
            )
        return decision

