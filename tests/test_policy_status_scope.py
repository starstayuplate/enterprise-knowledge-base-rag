import pytest

from app.retrieval.policy_status_scope import PolicySource, PolicyStatusScope


def build_scope() -> PolicyStatusScope:
    return PolicyStatusScope(
        sources=[
            PolicySource("current", "当前指引", "public_as_fetched"),
            PolicySource("old-2022", "2022办法", "historical_2022_not_current"),
            PolicySource("old-2023", "2023指引", "historical_before_change"),
        ],
        explicit_reference_markers={
            "old-2022": ("2022年差旅办法",),
            "old-2023": ("2023年审批指引",),
        },
    )


def test_ordinary_question_excludes_all_explicit_history():
    decision = build_scope().decide(question="目前租车需要什么材料？")

    assert decision.allowed_document_ids == frozenset({"current"})
    assert decision.excluded_historical_source_ids == ("old-2022", "old-2023")
    assert decision.explicitly_reincluded_source_ids == ()


def test_named_historical_source_is_reincluded_without_reincluding_other_history():
    decision = build_scope().decide(
        question="2022年差旅办法与当前指引有什么不同？"
    )

    assert decision.allowed_document_ids == frozenset({"current", "old-2022"})
    assert decision.excluded_historical_source_ids == ("old-2023",)
    assert decision.explicitly_reincluded_source_ids == ("old-2022",)


def test_upstream_document_scope_is_intersected_and_never_widened():
    decision = build_scope().decide(
        question="2022年差旅办法与当前指引有什么不同？",
        upstream_allowed_document_ids={"old-2022"},
    )

    assert decision.allowed_document_ids == frozenset({"old-2022"})


def test_rejects_markers_for_a_nonhistorical_source():
    with pytest.raises(ValueError, match="只能配置给历史来源"):
        PolicyStatusScope(
            sources=[PolicySource("current", "当前", "public_as_fetched")],
            explicit_reference_markers={"current": ("当前",)},
        )
