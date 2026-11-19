"""Opt-in query-aware scope for explicitly historical policy sources."""

from __future__ import annotations

from dataclasses import dataclass


HISTORICAL_STATUS_PREFIX = "historical_"


@dataclass(frozen=True, slots=True)
class PolicySource:
    source_id: str
    title: str
    policy_status: str

    @property
    def is_historical(self) -> bool:
        return self.policy_status.startswith(HISTORICAL_STATUS_PREFIX)


@dataclass(frozen=True, slots=True)
class PolicyScopeDecision:
    allowed_document_ids: frozenset[str]
    excluded_historical_source_ids: tuple[str, ...]
    explicitly_reincluded_source_ids: tuple[str, ...]


class PolicyStatusScope:
    """Exclude known history unless the question explicitly names it.

    The alias map is deliberately reviewed data instead of fuzzy similarity.
    An upstream document restriction is always intersected and can never be
    widened by this candidate.
    """

    def __init__(
        self,
        *,
        sources: list[PolicySource],
        explicit_reference_markers: dict[str, tuple[str, ...]],
    ) -> None:
        source_ids = [source.source_id for source in sources]
        if len(source_ids) != len(set(source_ids)):
            raise ValueError("制度来源ID不能重复")
        historical_ids = {
            source.source_id for source in sources if source.is_historical
        }
        unknown = set(explicit_reference_markers) - historical_ids
        if unknown:
            raise ValueError("显式历史标记只能配置给历史来源")
        if any(
            not markers or any(not marker.strip() for marker in markers)
            for markers in explicit_reference_markers.values()
        ):
            raise ValueError("显式历史标记不能为空")
        self._sources = tuple(sources)
        self._markers = {
            source_id: tuple(markers)
            for source_id, markers in explicit_reference_markers.items()
        }

    def decide(
        self,
        *,
        question: str,
        upstream_allowed_document_ids: set[str] | None = None,
    ) -> PolicyScopeDecision:
        if not question.strip():
            raise ValueError("问题不能为空")
        available = {source.source_id for source in self._sources}
        if upstream_allowed_document_ids is not None:
            available &= upstream_allowed_document_ids

        excluded: list[str] = []
        reincluded: list[str] = []
        allowed: set[str] = set()
        for source in self._sources:
            if source.source_id not in available:
                continue
            if not source.is_historical:
                allowed.add(source.source_id)
                continue
            markers = self._markers.get(source.source_id, ())
            explicitly_requested = (
                source.source_id in question
                or any(marker in question for marker in markers)
            )
            if explicitly_requested:
                allowed.add(source.source_id)
                reincluded.append(source.source_id)
            else:
                excluded.append(source.source_id)

        return PolicyScopeDecision(
            allowed_document_ids=frozenset(allowed),
            excluded_historical_source_ids=tuple(sorted(excluded)),
            explicitly_reincluded_source_ids=tuple(sorted(reincluded)),
        )
