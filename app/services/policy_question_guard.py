"""Opt-in V4 deterministic guards for policy-question applicability.

The guard runs after history rewriting and before retrieval.  It only blocks
questions when a high-risk condition is deterministically missing; it never
fills a business fact from model memory and never calls an LLM.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from app.models.generation import GenerationResult


QUESTION_GUARD_VERSION = "policy-question-guard-v4-candidate-01"
DEFAULT_QUESTION_GUARD_MODE = "disabled"

_FUNDING_PATTERNS = (
    "竞争性科研经费",
    "非竞争性科研经费",
    "学校行政预算经费",
    "行政预算经费",
    "行政经费",
    "其他经费",
    "附属医院经费",
)

_PERSONNEL_PATTERNS = (
    "院士",
    "校领导",
    "校长助理",
    "党政领导",
    "党政管理人员",
    "管理岗位",
    "专业技术岗位",
    "正高级",
    "副高级",
    "正教授",
    "副教授",
    "教授",
    "其他人员",
    "学生",
    "离退休人员",
    "校外人员",
    "受邀人员",
)

_KNOWN_BARE_CITIES = (
    "北京",
    "上海",
    "广州",
    "深圳",
    "三亚",
    "武汉",
    "珠海",
    "中山",
)

_TRANSPORT_PATTERNS = (
    "飞机",
    "高铁",
    "城际",
    "动车",
    "火车",
    "直达",
    "特快",
    "快速",
    "轮船",
    "G车",
    "C车",
    "D车",
    "Z/T",
    "K车",
)

_LATEST_SCOPE_PATTERN = re.compile(
    r"最新|现行|目前(?:仍|还|执行|适用)|当前(?:仍|还|执行|适用)|"
    r"现在(?:仍|还|执行|适用)|截至\s*\d{4}年?(?:\d{1,2}月)?|"
    r"(?:仍然|是否仍|是否还|还)有效"
)

_NORMATIVE_PATTERN = re.compile(
    r"规定|标准|制度|办法|要求|流程|报销|审批|补助|费用|有效|执行|适用"
)

_CORPUS_BOUNDED_PATTERNS = (
    "按本次采集",
    "根据本次采集",
    "本次采集的",
    "按现有资料",
    "根据现有资料",
    "按目前资料",
    "根据目前资料",
    "按当前资料",
    "根据当前资料",
    "按这批资料",
    "根据这批资料",
    "在这批资料中",
)

_HISTORICAL_TO_LATER_YEAR_PATTERN = re.compile(
    r"(?:只凭|依据|根据)[^。！？]{0,80}?(?P<source_year>20\d{2})年?"
    r"[^。！？]{0,100}?(?:断言|确认|证明)[^。！？]{0,80}?"
    r"(?P<target_year>20\d{2})年?[^。！？]{0,80}?(?:仍|还|现行|当前)"
)

_INSTITUTION_PATTERN = re.compile(r"[\u4e00-\u9fff]{2,20}大学")


@dataclass(frozen=True, slots=True)
class GuardDecision:
    reason_code: str
    detail: str
    missing_fields: tuple[str, ...] = ()

    def to_generation_result(self) -> GenerationResult:
        return GenerationResult(
            status="refused",
            answer=None,
            citations=[],
            detail=self.detail,
        )


def _contains_any(question: str, patterns: tuple[str, ...]) -> bool:
    return any(pattern in question for pattern in patterns)


def _has_city(question: str) -> bool:
    without_scope_institution = question.replace("中山大学", "")
    if _contains_any(without_scope_institution, _KNOWN_BARE_CITIES):
        return True
    return bool(
        re.search(
            r"[\u4e00-\u9fff]{2,8}(?:市|自治州|地区|盟)(?:出差|住宿|公务)?",
            without_scope_institution,
        )
    )


def _is_specific_lodging_amount_question(question: str) -> bool:
    if "住宿" not in question:
        return False
    if _contains_any(question, ("调剂", "差异", "比较")):
        return False
    if _contains_any(question, ("多少", "上限", "额度", "能报", "可报")):
        return True
    return bool(re.search(r"住宿费?标准(?:分别)?(?:是|为)什么", question))


def _is_specific_transport_class_question(question: str) -> bool:
    return (
        _contains_any(question, ("席别", "舱位", "座位", "几等座", "可乘坐", "能坐"))
        and _contains_any(question, _TRANSPORT_PATTERNS)
    )


def _is_unresolved_latest_scope(question: str) -> bool:
    historical_gap = _HISTORICAL_TO_LATER_YEAR_PATTERN.search(question)
    if historical_gap and int(historical_gap.group("target_year")) > int(
        historical_gap.group("source_year")
    ):
        return True
    if _contains_any(question, _CORPUS_BOUNDED_PATTERNS):
        return False
    return bool(
        _LATEST_SCOPE_PATTERN.search(question)
        and _NORMATIVE_PATTERN.search(question)
    )


def _clarification_decision(missing_fields: list[str]) -> GuardDecision:
    fields = tuple(dict.fromkeys(missing_fields))
    joined = "、".join(fields)
    return GuardDecision(
        reason_code="missing_user_applicability_conditions",
        missing_fields=fields,
        detail=(
            "根据现有信息还不能确定适用规则。"
            f"请补充：{joined}。补充后再进行检索。"
        ),
    )


def _outside_institution(question: str) -> str | None:
    institutions = _INSTITUTION_PATTERN.findall(question.replace("中山大学", ""))
    for institution in institutions:
        return institution
    return None


def _is_public_airfare_exception_question(question: str) -> bool:
    return "公务机票" in question and _contains_any(
        question,
        ("不购买", "不买", "免于购买", "可以不", "能不能不"),
    )


def _is_vague_reimbursement_question(question: str) -> bool:
    return (
        _contains_any(question, ("我这个", "这个能", "这项能", "这笔能"))
        and _contains_any(question, ("报多少", "能不能报", "可以报", "如何报", "怎么报"))
    )


class PolicyQuestionGuard:
    """Conservative V4 guard; no retrieval, model or mutable state."""

    version = QUESTION_GUARD_VERSION

    def evaluate(self, question: str) -> GuardDecision | None:
        normalized = question.strip()
        if not normalized:
            return _clarification_decision(["具体问题"])

        if _is_unresolved_latest_scope(normalized):
            return GuardDecision(
                reason_code="unverified_current_version_scope",
                detail=(
                    "根据现有资料无法确认该问题所要求的最新或现行版本。"
                    "本知识库中的部分公开指引未取得完整生效日期或版本替代关系，"
                    "请提供目标日期对应的正式文件，或改为询问本次采集资料中的具体规定。"
                ),
            )

        outside_institution = _outside_institution(normalized)
        if outside_institution is not None:
            return GuardDecision(
                reason_code="institution_outside_corpus_scope",
                detail=(
                    "根据现有资料无法回答该问题。"
                    f"当前知识库范围是中山大学制度，不能把这些规定迁移为{outside_institution}的标准。"
                    "请提供该机构自己的正式制度。"
                ),
            )

        if _is_public_airfare_exception_question(normalized):
            return _clarification_decision(
                [
                    "购票渠道",
                    "人员身份及公务卡资格",
                    "是否符合规定的其他例外",
                ]
            )

        if _is_vague_reimbursement_question(normalized):
            return _clarification_decision(
                [
                    "具体费用类型",
                    "人员岗位或身份",
                    "经费类别",
                    "目的地及相关业务条件",
                ]
            )

        missing: list[str] = []
        if _is_specific_lodging_amount_question(normalized):
            if not _has_city(normalized):
                missing.append("出差城市")
            if not _contains_any(normalized, _PERSONNEL_PATTERNS):
                missing.append("人员岗位或职级")
            if not _contains_any(normalized, _FUNDING_PATTERNS):
                missing.append("经费类别")

        if _is_specific_transport_class_question(normalized):
            if not _contains_any(normalized, _PERSONNEL_PATTERNS):
                missing.append("人员岗位或职级")
            if not _contains_any(normalized, _FUNDING_PATTERNS):
                missing.append("经费类别")

        if missing:
            return _clarification_decision(missing)
        return None


def build_policy_question_guard(mode: str) -> PolicyQuestionGuard | None:
    normalized = mode.strip().lower()
    if normalized == "disabled":
        return None
    if normalized == "v4_candidate":
        return PolicyQuestionGuard()
    raise ValueError("RAG_QUESTION_GUARD_MODE必须为disabled或v4_candidate")
