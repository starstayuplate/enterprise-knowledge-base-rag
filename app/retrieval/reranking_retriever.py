from typing import Any

from app.models.retrieval import SearchResult


class RerankingRetriever:
    def __init__(
        self,
        candidate_retriever: Any,
        reranker: Any,
    ) -> None:
        self._candidate_retriever = (
            candidate_retriever
        )
        self._reranker = reranker

    def retrieve(
        self,
        question: str,
    ) -> list[SearchResult]:
        candidates = (
            self._candidate_retriever
            .retrieve(question)
        )

        return self._reranker.rerank(
            question=question,
            candidates=candidates,
        )