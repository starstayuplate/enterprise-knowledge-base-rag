from app.retrieval.policy_scoped_retriever import PolicyScopedRetriever
from app.retrieval.policy_status_scope import PolicySource, PolicyStatusScope


class RecordingRetriever:
    def __init__(self) -> None:
        self.calls: list[tuple[str, set[str] | None, str]] = []

    def retrieve(self, question: str, allowed_document_ids=None):
        self.calls.append((question, allowed_document_ids, "retrieve"))
        return []

    def retrieve_with_trace(self, question: str, allowed_document_ids=None):
        self.calls.append((question, allowed_document_ids, "trace"))
        return "trace-output"


def _wrapper() -> tuple[PolicyScopedRetriever, RecordingRetriever]:
    inner = RecordingRetriever()
    scope = PolicyStatusScope(
        sources=[
            PolicySource("current", "现行附件", "public_as_fetched"),
            PolicySource("old", "2022旧办法", "historical_2022_not_current"),
        ],
        explicit_reference_markers={"old": ("2022旧办法",)},
    )
    return PolicyScopedRetriever(retriever=inner, policy_scope=scope), inner


def test_wrapper_excludes_history_before_plain_retrieval() -> None:
    wrapper, inner = _wrapper()

    assert wrapper.retrieve("当前合同门槛是多少？") == []
    assert inner.calls == [
        ("当前合同门槛是多少？", {"current"}, "retrieve")
    ]


def test_wrapper_reincludes_named_history_before_traced_retrieval() -> None:
    wrapper, inner = _wrapper()

    output = wrapper.retrieve_with_trace("2022旧办法的门槛是多少？")

    assert output == "trace-output"
    assert inner.calls == [
        ("2022旧办法的门槛是多少？", {"current", "old"}, "trace")
    ]


def test_wrapper_never_widens_upstream_document_scope() -> None:
    wrapper, inner = _wrapper()

    wrapper.retrieve_with_trace(
        "2022旧办法的门槛是多少？",
        allowed_document_ids={"current"},
    )

    assert inner.calls == [
        ("2022旧办法的门槛是多少？", {"current"}, "trace")
    ]
