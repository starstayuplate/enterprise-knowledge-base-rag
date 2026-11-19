import numpy as np

from app.embeddings.validation import validate_embedding_matrix
from app.models.chunk import ChunkRecord


QUERY_INSTRUCTION = "为这个句子生成表示以用于检索相关文章："


def encode_query(
    query: str,
    model,
) -> np.ndarray:
    cleaned_query = query.strip()
    if not cleaned_query:
        raise ValueError("问题为空！")

    dimension = model.get_embedding_dimension()
    model_inputs = [QUERY_INSTRUCTION + cleaned_query]
    question_vectors = model.encode(
        model_inputs,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    question_vectors = np.asarray(question_vectors, dtype=np.float32)
    validate_embedding_matrix(["query"], question_vectors, dimension)

    return question_vectors


def encode_chunks(
    chunks: list[ChunkRecord],
    model,
    batch_size: int,
) -> tuple[list[str], np.ndarray]:
    if batch_size <= 0:
        raise ValueError("batch size要大于0")

    dimension = model.get_embedding_dimension()
    chunk_ids = []
    texts = []

    if not chunks:
        vectors = np.empty((0, dimension), dtype=np.float32)
        validate_embedding_matrix([], vectors, dimension)
        return [], vectors

    for chunk in chunks:
        chunk_ids.append(chunk.chunk_id)
        texts.append(chunk.text)

    vectors = model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )

    vectors = np.asarray(vectors, dtype=np.float32)

    validate_embedding_matrix(chunk_ids, vectors, dimension)
    return (chunk_ids, vectors)
