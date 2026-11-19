from collections.abc import Callable

from app.models.retrieval import SearchResult


PairScorer = Callable[
    [list[tuple[str, str]]],
    list[float],
]


class Reranker:
    def __init__(
        self,
        score_pairs: PairScorer,
        top_k: int,
    ) -> None:
        if top_k <= 0:
            raise ValueError("top_k必须大于0")

        self._score_pairs = score_pairs
        self._top_k = top_k

    def rerank(
        self,
        question: str,
        candidates: list[SearchResult],
    ) -> list[SearchResult]:
        if not question.strip():
            raise ValueError("问题不能为空")

        if not candidates:
            return []

        pairs = [
            (
                question,
                candidate.chunk.text,
            )
            for candidate in candidates
        ]
        scores = self._score_pairs(pairs)

        if len(scores) != len(candidates):
            raise ValueError(
                "分数数量必须与候选数量一致"
            )

        scored_candidates = list(
            zip(
                candidates,
                scores,
                strict=True,
            )
        )
        scored_candidates.sort(
            key=lambda item: (
                -item[1],
                item[0].chunk.chunk_id,
            )
        )

        results = []
        for rank, (
            candidate,
            score,
        ) in enumerate(
            scored_candidates[:self._top_k],
            start=1,
        ):
            results.append(
                SearchResult(
                    rank=rank,
                    score=float(score),
                    chunk=candidate.chunk,
                )
            )

        return results