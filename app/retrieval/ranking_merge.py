"""Deterministic diversity merge for bounded subquery rankings."""

from app.models.chunk import ChunkRecord
from app.models.retrieval import SearchResult


def round_robin_rankings(
    rankings: list[list[SearchResult]],
    *,
    top_k: int,
) -> list[SearchResult]:
    """Take one result per ranking per round, deduplicating by chunk ID."""
    if not rankings:
        raise ValueError("排名列表不能为空")
    if top_k <= 0:
        raise ValueError("top_k必须大于0")

    selected: list[tuple[float, ChunkRecord]] = []
    seen: set[str] = set()
    max_length = max((len(ranking) for ranking in rankings), default=0)
    for position in range(max_length):
        for ranking in rankings:
            if position >= len(ranking):
                continue
            result = ranking[position]
            chunk_id = result.chunk.chunk_id
            if chunk_id in seen:
                continue
            seen.add(chunk_id)
            selected.append((result.score, result.chunk))
            if len(selected) == top_k:
                return [
                    SearchResult(rank=rank, score=score, chunk=chunk)
                    for rank, (score, chunk) in enumerate(selected, start=1)
                ]
    return [
        SearchResult(rank=rank, score=score, chunk=chunk)
        for rank, (score, chunk) in enumerate(selected, start=1)
    ]


def append_unique_rankings(
    primary: list[SearchResult],
    supplemental: list[list[SearchResult]],
    *,
    max_per_supplemental_ranking: int,
    max_total: int,
) -> list[SearchResult]:
    """Keep every primary result, then append bounded diverse supplements."""
    if max_per_supplemental_ranking < 0:
        raise ValueError("每个补充排名的上限不能为负数")
    if max_total < len(primary):
        raise ValueError("max_total不能小于主排名长度")

    selected: list[tuple[float, ChunkRecord]] = [
        (result.score, result.chunk) for result in primary
    ]
    seen = {result.chunk.chunk_id for result in primary}
    for position in range(max_per_supplemental_ranking):
        for ranking in supplemental:
            if position >= len(ranking):
                continue
            result = ranking[position]
            if result.chunk.chunk_id in seen:
                continue
            seen.add(result.chunk.chunk_id)
            selected.append((result.score, result.chunk))
            if len(selected) == max_total:
                return [
                    SearchResult(rank=rank, score=score, chunk=chunk)
                    for rank, (score, chunk) in enumerate(selected, start=1)
                ]
    return [
        SearchResult(rank=rank, score=score, chunk=chunk)
        for rank, (score, chunk) in enumerate(selected, start=1)
    ]
