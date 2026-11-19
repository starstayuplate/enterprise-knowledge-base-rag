"""Small, bounded rule-based decomposition for explicit multi-part questions."""

from __future__ import annotations

import re


MAX_EXPLICIT_SUBQUERIES_PER_REQUEST = 18


class TooManyExplicitSubqueriesError(ValueError):
    """The question has more explicit parts than one request can cover safely."""

    def __init__(self, *, detected_count: int, supported_count: int) -> None:
        self.detected_count = detected_count
        self.supported_count = supported_count
        super().__init__(
            f"当前问题包含{detected_count}个独立问点，"
            f"超过单次可安全处理的{supported_count}个。"
            "为保证每项回答都有直接证据，请拆分为多个问题后重新提问。"
        )

QUESTION_BOUNDARY = re.compile(r"[？?；;。]+")
CLAUSE_BOUNDARY = re.compile(r"[，,]+")
QUESTION_MARKERS = (
    "多少",
    "什么",
    "哪些",
    "如何",
    "怎么",
    "是否",
    "能否",
    "谁",
    "多久",
    "分别",
)

SHARED_SUBJECT_TWO_FIELD_QUESTION = re.compile(
    r"^(?P<subject>.+?的)"
    r"(?P<first>[^和及与、，,？?]{2,16})"
    r"(?:和|及|与)"
    r"(?P<second>[^和及与、，,？?]{2,16}?)"
    r"(?:是)?什么[？?]?$"
)


def _is_question_clause(text: str) -> bool:
    return any(marker in text for marker in QUESTION_MARKERS)


def decompose_question(
    question: str,
    *,
    max_queries: int | None = None,
) -> list[str]:
    """Return the original question plus bounded explicit subquestions.

    This does not call an LLM and does not invent hidden intents. Comma-separated
    clauses are split only when at least two clauses independently contain a
    question marker such as ``什么`` or ``多少``. By default every detected
    explicit subquestion is returned; callers may provide a positive hard limit
    when they have a separate resource budget.
    """
    clean = question.strip()
    if not clean:
        raise ValueError("问题不能为空")
    if max_queries is not None and max_queries <= 0:
        raise ValueError("max_queries必须大于0")

    candidates = [clean]
    shared_subject_match = SHARED_SUBJECT_TWO_FIELD_QUESTION.fullmatch(clean)
    if shared_subject_match is not None:
        subject = shared_subject_match.group("subject")
        candidates.extend(
            [
                f"{subject}{shared_subject_match.group('first')}是什么",
                f"{subject}{shared_subject_match.group('second')}是什么",
            ]
        )
    for sentence in QUESTION_BOUNDARY.split(clean):
        sentence = sentence.strip()
        if not sentence:
            continue
        clauses = [part.strip() for part in CLAUSE_BOUNDARY.split(sentence) if part.strip()]
        question_clauses = [part for part in clauses if _is_question_clause(part)]
        if len(question_clauses) >= 2:
            candidates.extend(question_clauses)
        elif _is_question_clause(sentence) and sentence != clean:
            candidates.append(sentence)

    unique: list[str] = []
    seen: set[str] = set()
    for candidate in candidates:
        normalized = candidate.rstrip("？?；;。").strip()
        if len(normalized) < 4 or normalized in seen:
            continue
        seen.add(normalized)
        unique.append(normalized)
        if max_queries is not None and len(unique) == max_queries:
            break
    return unique


def decompose_question_with_budget(
    question: str,
    *,
    max_explicit_subqueries: int = MAX_EXPLICIT_SUBQUERIES_PER_REQUEST,
) -> list[str]:
    """Return all explicit queries or raise instead of silently dropping parts."""
    if max_explicit_subqueries < 0:
        raise ValueError("max_explicit_subqueries不能为负数")
    queries = decompose_question(question)
    explicit_count = len(queries) - 1
    if explicit_count > max_explicit_subqueries:
        raise TooManyExplicitSubqueriesError(
            detected_count=explicit_count,
            supported_count=max_explicit_subqueries,
        )
    return queries
