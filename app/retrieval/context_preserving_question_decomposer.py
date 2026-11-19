"""Bounded explicit decomposition that retains shared applicability context."""

from __future__ import annotations

from app.retrieval.question_decomposer import (
    CLAUSE_BOUNDARY,
    MAX_EXPLICIT_SUBQUERIES_PER_REQUEST,
    QUESTION_BOUNDARY,
    TooManyExplicitSubqueriesError,
    _is_question_clause,
)


_ADDITIONAL_QUESTION_MARKERS = ("哪个", "哪种", "哪类", "哪档")


def _is_explicit_question_clause(text: str) -> bool:
    return _is_question_clause(text) or any(
        marker in text for marker in _ADDITIONAL_QUESTION_MARKERS
    )


def _join_context(context: list[str], question_clause: str) -> str:
    selected = [part for part in context[-2:] if part]
    if not selected:
        return question_clause
    return "。".join([*selected, question_clause])


def decompose_question_with_context_budget(
    question: str,
    *,
    max_explicit_subqueries: int = MAX_EXPLICIT_SUBQUERIES_PER_REQUEST,
) -> list[str]:
    """Return the original query plus explicit subqueries with shared context.

    Previous declarative sentences and non-question clauses are copied into a
    supplemental query so that pronouns such as ``该人员`` do not lose the
    person's identity, funding type or transport type during retrieval.
    """
    clean = question.strip()
    if not clean:
        raise ValueError("问题不能为空")
    if max_explicit_subqueries < 0:
        raise ValueError("max_explicit_subqueries不能为负数")

    candidates = [clean]
    prior_context: list[str] = []
    for raw_sentence in QUESTION_BOUNDARY.split(clean):
        sentence = raw_sentence.strip()
        if not sentence:
            continue
        clauses = [
            part.strip()
            for part in CLAUSE_BOUNDARY.split(sentence)
            if part.strip()
        ]
        question_clauses = [
            part for part in clauses if _is_explicit_question_clause(part)
        ]
        local_context = [
            part for part in clauses if not _is_explicit_question_clause(part)
        ]
        shared_context = [*prior_context, *local_context]
        if len(question_clauses) >= 2:
            candidates.extend(
                _join_context(shared_context, clause)
                for clause in question_clauses
            )
        elif _is_explicit_question_clause(sentence) and sentence != clean:
            candidates.append(_join_context(prior_context, sentence))
        if not question_clauses:
            prior_context.append(sentence)
        elif local_context:
            prior_context.extend(local_context)

    unique: list[str] = []
    seen: set[str] = set()
    for candidate in candidates:
        normalized = candidate.rstrip("？?；;。").strip()
        if len(normalized) < 4 or normalized in seen:
            continue
        seen.add(normalized)
        unique.append(normalized)

    explicit_count = len(unique) - 1
    if explicit_count > max_explicit_subqueries:
        raise TooManyExplicitSubqueriesError(
            detected_count=explicit_count,
            supported_count=max_explicit_subqueries,
        )
    return unique
