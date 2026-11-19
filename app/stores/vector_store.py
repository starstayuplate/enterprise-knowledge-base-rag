from pathlib import Path

import faiss
import numpy as np

from app.models.chunk import ChunkRecord
from app.models.retrieval import FaissIndexMetadata, SearchResult


def build_index(vectors: np.ndarray) -> faiss.IndexFlatIP:
    if vectors.ndim != 2:
        raise ValueError("非二维矩阵")

    if vectors.dtype != np.float32:
        raise ValueError("类型错误")

    dimension = vectors.shape[1]
    if dimension <= 0:
        raise ValueError("维度小于等于零")

    index = faiss.IndexFlatIP(dimension)
    index.add(vectors)

    return index


def search_index(
    index: faiss.IndexFlatIP,
    query_vectors: np.ndarray,
    chunks: list[ChunkRecord],
    top_k: int,
) -> list[SearchResult]:
    if top_k <= 0:
        raise ValueError("top_k要大于0")
    if query_vectors.ndim != 2:
        raise ValueError("query要二维矩阵")
    if query_vectors.shape[0] != 1:
        raise ValueError("query行数要1")
    if query_vectors.dtype != np.float32:
        raise ValueError("向量float类型")
    if query_vectors.shape[1] != index.d:
        raise ValueError("query维度要与index.d相同")
    if index.ntotal != len(chunks):
        raise ValueError("index数量要与chunks数量相同")
    if index.ntotal == 0:
        return []

    effective_k = min(top_k, index.ntotal)
    results: list[SearchResult] = []
    scores, positions = index.search(query_vectors, effective_k)
    for rank, (score, position) in enumerate(
        zip(scores[0], positions[0]),
        start=1,
    ):
        result = SearchResult(
            rank=rank,
            score=float(score),
            chunk=chunks[int(position)],
        )
        results.append(result)
    return results


def validate_index_metadata(
    index: faiss.IndexFlatIP,
    metadata: FaissIndexMetadata,
) -> None:
    if index.ntotal != len(metadata.chunks):
        raise ValueError("index.ntotal != len(metadata.chunks)")

    if index.d != metadata.embedding.dimension:
        raise ValueError("index.d != metadata.embedding.dimension")

    if not metadata.embedding.normalized:
        raise ValueError("metadata.embedding.normalized not True")

    if metadata.embedding.dtype != "float32":
        raise ValueError("metadata.embedding.dtype != float32")

    if index.metric_type != faiss.METRIC_INNER_PRODUCT:
        raise ValueError("索引必须使用IndexFlatIP内积")

    chunk_ids = [chunk.chunk_id for chunk in metadata.chunks]
    if len(set(chunk_ids)) != len(chunk_ids):
        raise ValueError("chunk_id 不唯一")


def save_index_bundle(
    index: faiss.IndexFlatIP,
    metadata: FaissIndexMetadata,
    index_path: Path,
    metadata_path: Path,
) -> None:
    validate_index_metadata(index, metadata)
    index_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)

    faiss.write_index(index, str(index_path))
    dump = metadata.model_dump_json(indent=2)
    metadata_path.write_text(dump, encoding="utf-8")


def load_index_bundle(
    index_path: Path,
    metadata_path: Path,
) -> tuple[faiss.IndexFlatIP, FaissIndexMetadata]:
    if not index_path.is_file():
        raise FileNotFoundError(index_path)
    if not metadata_path.is_file():
        raise FileNotFoundError(metadata_path)

    index = faiss.read_index(str(index_path))
    json_str = metadata_path.read_text(encoding="utf-8")
    metadata = FaissIndexMetadata.model_validate_json(json_str)
    validate_index_metadata(index, metadata)
    return index, metadata
