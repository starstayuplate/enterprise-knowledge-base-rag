import pytest

from app.retrieval.policy_status_scope import PolicySource
from app.retrieval.policy_status_scope_v2 import (
    ReviewedPatternPolicyStatusScope,
)


def _scope() -> ReviewedPatternPolicyStatusScope:
    return ReviewedPatternPolicyStatusScope(
        sources=[
            PolicySource("current", "当前指引", "public_as_fetched"),
            PolicySource("old", "旧办法", "historical_2022_not_current"),
        ],
        explicit_reference_markers={"old": ("2022年办法",)},
        explicit_reference_patterns={
            "old": (r"(?:按|根据)2022年(?:的)?表格",),
        },
    )


def test_reviewed_pattern_handles_wording_variation() -> None:
    decision = _scope().decide(question="根据2022年的表格，席别是什么？")

    assert decision.allowed_document_ids == frozenset({"current", "old"})
    assert decision.explicitly_reincluded_source_ids == ("old",)
    assert decision.excluded_historical_source_ids == ()


def test_reviewed_pattern_never_widens_upstream_scope() -> None:
    decision = _scope().decide(
        question="根据2022年的表格，席别是什么？",
        upstream_allowed_document_ids={"current"},
    )

    assert decision.allowed_document_ids == frozenset({"current"})


def test_reviewed_pattern_rejects_nonhistorical_configuration() -> None:
    with pytest.raises(ValueError, match="只能配置给历史来源"):
        ReviewedPatternPolicyStatusScope(
            sources=[PolicySource("current", "当前", "public_as_fetched")],
            explicit_reference_markers={},
            explicit_reference_patterns={"current": (r"2022年",)},
        )

