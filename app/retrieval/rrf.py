from app.models.chunk import ChunkRecord
from app.models.retrieval import SearchResult


def reciprocal_rank_fusion(
    rankings: list[list[SearchResult]],
    top_k: int,
    rank_constant: int = 60,
) -> list[SearchResult]:
    if len(rankings) < 2:
        raise ValueError("至少需要两组排名")
    if top_k <= 0:
        raise ValueError("top_k必须大于0")
    if rank_constant <= 0:
        raise ValueError("rank_constant必须大于0")

    scores: dict[str, float] = {}
    chunks_by_id: dict[str, ChunkRecord] = {}

    for ranking in rankings:
        seen_in_ranking: set[str] = set()

        for position, result in enumerate(
            ranking,
            start=1,
        ):
            chunk_id = result.chunk.chunk_id

            if chunk_id in seen_in_ranking:
                raise ValueError(
                    "单组排名中chunk_id不能重复"
                )
            seen_in_ranking.add(chunk_id)

            known_chunk = chunks_by_id.get(chunk_id)
            if (
                known_chunk is not None
                and known_chunk != result.chunk
            ):
                raise ValueError(
                    "相同chunk_id的元数据不一致"
                )

            chunks_by_id[chunk_id] = result.chunk
            contribution = 1.0 / (
                rank_constant + position
            )
            scores[chunk_id] = (
                scores.get(chunk_id, 0.0)
                + contribution
            )

    ranked_ids = sorted(
        scores,
        key=lambda chunk_id: (
            -scores[chunk_id],
            chunk_id,
        ),
    )

    fused_results = []
    for rank, chunk_id in enumerate(
        ranked_ids[:top_k],
        start=1,
    ):
        fused_results.append(
            SearchResult(
                rank=rank,
                score=scores[chunk_id],
                chunk=chunks_by_id[chunk_id],
            )
        )

    return fused_results