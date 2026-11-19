from app.models.retrieval import SearchResult
from app.retrieval.bm25_retriever import (
    BM25Retriever,
)
from app.retrieval.retriever import FaissRetriever
from app.retrieval.rrf import (
    reciprocal_rank_fusion,
)


class HybridRetriever:
    def __init__(
        self,
        dense_retriever: FaissRetriever,
        bm25_retriever: BM25Retriever,
        top_k: int,
        rank_constant: int = 60,
    ) -> None:
        if top_k <= 0:
            raise ValueError("top_k必须大于0")
        if rank_constant <= 0:
            raise ValueError(
                "rank_constant必须大于0"
            )

        self._dense_retriever = dense_retriever
        self._bm25_retriever = bm25_retriever
        self._top_k = top_k
        self._rank_constant = rank_constant

    def retrieve(
        self,
        question: str,
    ) -> list[SearchResult]:
        dense_results = (
            self._dense_retriever.retrieve(question)
        )
        bm25_results = (
            self._bm25_retriever.retrieve(question)
        )

        return reciprocal_rank_fusion(
            rankings=[
                dense_results,
                bm25_results,
            ],
            top_k=self._top_k,
            rank_constant=self._rank_constant,
        )