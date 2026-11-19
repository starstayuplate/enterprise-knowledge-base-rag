import numpy as np


def validate_embedding_matrix(
    chunk_ids: list[str],
    vectors: np.ndarray,
    dimension: int,
) -> None:

    if dimension <= 0:
        raise ValueError("dimension必须大于0！")

    if vectors.ndim != 2:
        raise ValueError("必须使用2维矩阵")

    if vectors.shape[0] != len(chunk_ids):
        raise ValueError("切片数量要等于向量条数")

    if vectors.shape[1] != dimension:
        raise ValueError("向量列数必须等于模型维度")
