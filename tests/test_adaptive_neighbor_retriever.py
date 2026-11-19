from app.retrieval.adaptive_neighbor_retriever import AdaptiveNeighborRetriever


class _FakeRetriever:
    def __init__(self, label):
        self.label = label
        self.calls = []

    def retrieve(self, question, allowed_document_ids=None):
        self.calls.append((question, allowed_document_ids))
        return [self.label]

    def retrieve_with_trace(self, question, allowed_document_ids=None):
        self.calls.append((question, allowed_document_ids))
        return self.label


def test_adaptive_neighbor_uses_ordinary_path_for_one_query():
    ordinary = _FakeRetriever("ordinary")
    multi = _FakeRetriever("multi")
    retriever = AdaptiveNeighborRetriever(
        ordinary_retriever=ordinary,
        multi_part_retriever=multi,
        query_decomposer=lambda _: ["original"],
    )

    assert retriever.retrieve("question", {"DOC-1"}) == ["ordinary"]
    assert ordinary.calls == [("question", {"DOC-1"})]
    assert multi.calls == []


def test_adaptive_neighbor_uses_wider_path_for_explicit_subqueries():
    ordinary = _FakeRetriever("ordinary")
    multi = _FakeRetriever("multi")
    retriever = AdaptiveNeighborRetriever(
        ordinary_retriever=ordinary,
        multi_part_retriever=multi,
        query_decomposer=lambda _: ["original", "part-1", "part-2"],
    )

    assert retriever.retrieve_with_trace("question") == "multi"
    assert ordinary.calls == []
    assert multi.calls == [("question", None)]
