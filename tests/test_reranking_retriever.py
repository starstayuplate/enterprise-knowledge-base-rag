from app.models.chunk import ChunkRecord
from app.models.retrieval import SearchResult
from app.retrieval.reranking_retriever import (
    RerankingRetriever,
)


def make_result(
    chunk_id: str,
    rank: int,
) -> SearchResult:
    return SearchResult(
        rank=rank,
        score=1.0 / rank,
        chunk=ChunkRecord(
            chunk_id=chunk_id,
            document_id=chunk_id,
            source_filename=f"{chunk_id}.md",
            page_number=None,
            title=chunk_id,
            text=f"{chunk_id}的正文",
            chunk_index=0,
            token_count=1,
        ),
    )


class FakeCandidateRetriever:
    def __init__(
        self,
        candidates: list[SearchResult],
    ) -> None:
        self._candidates = candidates
        self.questions: list[str] = []

    def retrieve(
        self,
        question: str,
    ) -> list[SearchResult]:
        self.questions.append(question)
        return self._candidates


class FakeReranker:
    def __init__(
        self,
        output: list[SearchResult],
    ) -> None:
        self._output = output
        self.calls: list[tuple] = []

    def rerank(
        self,
        question: str,
        candidates: list[SearchResult],
    ) -> list[SearchResult]:
        self.calls.append((
            question,
            candidates,
        ))
        return self._output


def test_retrieves_candidates_then_reranks() -> None:
    old = make_result("DOC-009-old", 1)
    new = make_result("DOC-010-new", 2)

    candidate_retriever = (
        FakeCandidateRetriever([old, new])
    )
    reranked_output = [new, old]
    reranker = FakeReranker(
        output=reranked_output
    )
    retriever = RerankingRetriever(
        candidate_retriever=(
            candidate_retriever
        ),
        reranker=reranker,
    )

    results = retriever.retrieve(
        "现行住宿上限是多少？"
    )

    assert candidate_retriever.questions == [
        "现行住宿上限是多少？"
    ]
    assert reranker.calls == [(
        "现行住宿上限是多少？",
        [old, new],
    )]
    assert results == reranked_output