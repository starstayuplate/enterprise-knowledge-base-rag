def recall_at_k(
    retrieved_ids: list[str],
    relevant_ids: set[str],
    k: int,
) -> float:
    if k <= 0:
        raise ValueError("k<=0")
    if not relevant_ids:
        raise ValueError("正确来源集合为空")
    retrieved_top_k = set(retrieved_ids[:k])
    retrieved_relevant_ids = retrieved_top_k & relevant_ids
    return len(retrieved_relevant_ids) / len(relevant_ids)


def reciprocal_rank(
    retrieved_ids: list[str],
    relevant_ids: set[str],
) -> float:
    if not relevant_ids:
        raise ValueError("正确来源集合为空！")
    for rank, retrieved_id in enumerate(retrieved_ids, start=1):
        if retrieved_id in relevant_ids:
            return 1.0 / rank
    return 0.0


def mean_reciprocal_rank(
    reciprocal_ranks: list[float],
) -> float:
    if not reciprocal_ranks:
        raise ValueError("排名列表为空！")
    for score in reciprocal_ranks:
        if score < 0 or score > 1:
            raise ValueError("RR分数非法！")
    return sum(reciprocal_ranks) / len(reciprocal_ranks)
