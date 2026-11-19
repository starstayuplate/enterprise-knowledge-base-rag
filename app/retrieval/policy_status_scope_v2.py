"""Reviewed regex extension for explicitly requested historical sources.

Candidate-05 only supported literal substring aliases.  This opt-in wrapper
keeps that conservative baseline and adds reviewed regular expressions for
wording variations.  It never widens an upstream document restriction.
"""

from __future__ import annotations

import re

from app.retrieval.policy_status_scope import (
    PolicyScopeDecision,
    PolicySource,
    PolicyStatusScope,
)


class ReviewedPatternPolicyStatusScope:
    """Reinclude history only through a literal alias or reviewed regex."""

    def __init__(
        self,
        *,
        sources: list[PolicySource],
        explicit_reference_markers: dict[str, tuple[str, ...]],
        explicit_reference_patterns: dict[str, tuple[str, ...]],
    ) -> None:
        historical_ids = {
            source.source_id for source in sources if source.is_historical
        }
        unknown = set(explicit_reference_patterns) - historical_ids
        if unknown:
            raise ValueError("显式历史正则只能配置给历史来源")
        if any(
            not patterns or any(not pattern.strip() for pattern in patterns)
            for patterns in explicit_reference_patterns.values()
        ):
            raise ValueError("显式历史正则不能为空")

        self._base = PolicyStatusScope(
            sources=sources,
            explicit_reference_markers=explicit_reference_markers,
        )
        self._sources = tuple(sources)
        self._patterns = {
            source_id: tuple(re.compile(pattern) for pattern in patterns)
            for source_id, patterns in explicit_reference_patterns.items()
        }

    def decide(
        self,
        *,
        question: str,
        upstream_allowed_document_ids: set[str] | None = None,
    ) -> PolicyScopeDecision:
        base = self._base.decide(
            question=question,
            upstream_allowed_document_ids=upstream_allowed_document_ids,
        )
        available = {source.source_id for source in self._sources}
        if upstream_allowed_document_ids is not None:
            available &= upstream_allowed_document_ids

        pattern_matches = {
            source_id
            for source_id, patterns in self._patterns.items()
            if source_id in available
            and any(pattern.search(question) for pattern in patterns)
        }
        if not pattern_matches:
            return base

        allowed = set(base.allowed_document_ids) | pattern_matches
        excluded = set(base.excluded_historical_source_ids) - pattern_matches
        reincluded = set(base.explicitly_reincluded_source_ids) | pattern_matches
        return PolicyScopeDecision(
            allowed_document_ids=frozenset(allowed),
            excluded_historical_source_ids=tuple(sorted(excluded)),
            explicitly_reincluded_source_ids=tuple(sorted(reincluded)),
        )

