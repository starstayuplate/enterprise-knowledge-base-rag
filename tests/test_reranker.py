import pytest

from app.models.chunk import ChunkRecord
from app.models.retrieval import SearchResult
from app.retrieval.reranker import Reranker


def make_result(
    chunk_id: str,
    text: str,
    rank: int,
) -> SearchResult:
    chunk = ChunkRecord(
        chunk_id=chunk_id,
        document_id=f"doc-{chunk_id}",
        source_filename=f"{chunk_id}.md",
        page_number=None,
        title=chunk_id,
        text=text,
        chunk_index=0,
        token_count=1,
    )
    return SearchResult(
        rank=rank,
        score=1.0 / rank,
        chunk=chunk,
    )


class FakePairScorer:
    def __init__(
        self,
        scores: list[float],
    ) -> None:
        self._scores = scores
        self.received_pairs: list[
            tuple[str, str]
        ] = []

    def __call__(
        self,
        pairs: list[tuple[str, str]],
    ) -> list[float]:
        self.received_pairs = pairs
        return self._scores


def test_builds_pairs_and_reranks_top_k() -> None:
    candidates = [
        make_result(
            "DOC-009-old",
            "旧版住宿上限为400元",
            1,
        ),
        make_result(
            "DOC-010-new",
            "新版住宿上限为550元",
            2,
        ),
        make_result(
            "DOC-002-leave",
            "员工每年享受5天年假",
            3,
        ),
    ]
    scorer = FakePairScorer([
        2.0,
        8.0,
        -1.0,
    ])
    reranker = Reranker(
        score_pairs=scorer,
        top_k=2,
    )

    results = reranker.rerank(
        question="现在住宿上限是多少？",
        candidates=candidates,
    )

    assert scorer.received_pairs == [
        (
            "现在住宿上限是多少？",
            "旧版住宿上限为400元",
        ),
        (
            "现在住宿上限是多少？",
            "新版住宿上限为550元",
        ),
        (
            "现在住宿上限是多少？",
            "员工每年享受5天年假",
        ),
    ]
    assert [
        result.chunk.chunk_id
        for result in results
    ] == [
        "DOC-010-new",
        "DOC-009-old",
    ]
    assert [
        result.rank
        for result in results
    ] == [1, 2]
    assert [
        result.score
        for result in results
    ] == [8.0, 2.0]


def test_rejects_score_count_mismatch() -> None:
    candidates = [
        make_result("A", "正文A", 1),
        make_result("B", "正文B", 2),
    ]
    scorer = FakePairScorer([1.0])
    reranker = Reranker(
        score_pairs=scorer,
        top_k=2,
    )

    with pytest.raises(
        ValueError,
        match="分数数量",
    ):
        reranker.rerank(
            question="测试问题",
            candidates=candidates,
        )


@pytest.mark.parametrize(
    "question",
    ["", "   "],
)
def test_rejects_blank_question(
    question: str,
) -> None:
    reranker = Reranker(
        score_pairs=FakePairScorer([]),
        top_k=2,
    )

    with pytest.raises(
        ValueError,
        match="问题不能为空",
    ):
        reranker.rerank(
            question=question,
            candidates=[],
        )


def test_rejects_non_positive_top_k() -> None:
    with pytest.raises(
        ValueError,
        match="top_k必须大于0",
    ):
        Reranker(
            score_pairs=FakePairScorer([]),
            top_k=0,
        )