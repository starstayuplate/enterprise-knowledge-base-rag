from dataclasses import dataclass

from app.retrieval.historical_reference_pinned_retriever import (
    HistoricalReferencePinnedRetriever,
    should_pin_explicit_history,
)
from app.retrieval.policy_status_scope import PolicyScopeDecision


OLD_ONLY = PolicyScopeDecision(
    allowed_document_ids=frozenset({"current", "old"}),
    excluded_historical_source_ids=(),
    explicitly_reincluded_source_ids=("old",),
)


@dataclass
class FakeScope:
    decision: PolicyScopeDecision = OLD_ONLY

    def decide(self, *, question, upstream_allowed_document_ids=None):
        if upstream_allowed_document_ids is None:
            return self.decision
        allowed = self.decision.allowed_document_ids & upstream_allowed_document_ids
        reincluded = tuple(
            source_id
            for source_id in self.decision.explicitly_reincluded_source_ids
            if source_id in allowed
        )
        return PolicyScopeDecision(
            allowed_document_ids=frozenset(allowed),
            excluded_historical_source_ids=(),
            explicitly_reincluded_source_ids=reincluded,
        )


class FakeRetriever:
    def __init__(self):
        self.allowed = None

    def retrieve(self, question, allowed_document_ids=None):
        self.allowed = allowed_document_ids
        return []

    def retrieve_with_trace(self, question, allowed_document_ids=None):
        raise AssertionError("本测试不调用trace")


def test_single_explicit_historical_reference_is_pinned() -> None:
    assert should_pin_explicit_history("按2022年表格回答", OLD_ONLY)

    base = FakeRetriever()
    wrapped = HistoricalReferencePinnedRetriever(
        retriever=base, policy_scope=FakeScope()
    )
    wrapped.retrieve("按2022年表格回答")

    assert base.allowed == {"old"}


def test_history_current_comparison_keeps_both_sides() -> None:
    assert not should_pin_explicit_history(
        "2022年办法与当前规定有什么区别？", OLD_ONLY
    )

    base = FakeRetriever()
    wrapped = HistoricalReferencePinnedRetriever(
        retriever=base, policy_scope=FakeScope()
    )
    wrapped.retrieve("2022年办法与当前规定有什么区别？")

    assert base.allowed == {"current", "old"}


def test_two_dated_policies_keep_both_sides() -> None:
    assert not should_pin_explicit_history(
        "只按2022年野外细则和2023年审批指引回答", OLD_ONLY
    )


def test_pin_never_restores_a_source_removed_by_upstream_scope() -> None:
    base = FakeRetriever()
    wrapped = HistoricalReferencePinnedRetriever(
        retriever=base, policy_scope=FakeScope()
    )
    wrapped.retrieve(
        "按2022年表格回答", allowed_document_ids={"current"}
    )

    assert base.allowed == {"current"}

