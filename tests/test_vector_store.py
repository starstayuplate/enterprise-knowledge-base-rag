import numpy as np
import pytest
from pydantic import ValidationError
import json
import faiss

from app.models.chunk import ChunkRecord
from app.models.embedding import EmbeddingMetadata
from app.models.retrieval import FaissIndexMetadata
from app.stores.vector_store import (
    build_index,
    search_index,
    validate_index_metadata,
    save_index_bundle,
    load_index_bundle,
)


def test_normal_vector() -> None:
    vectors = np.zeros((3, 2), dtype=np.float32)
    result = build_index(vectors)
    assert result.ntotal == 3
    assert result.d == 2


def test_empty_vector() -> None:
    vectors = np.empty((0, 2), dtype=np.float32)
    result = build_index(vectors)
    assert result.ntotal == 0
    assert result.d == 2


def test_one_dim_reject() -> None:
    vectors = np.zeros((2,), dtype=np.float32)
    with pytest.raises(ValueError):
        build_index(vectors)


def test_dtype_reject() -> None:
    vectors = np.zeros((3, 2), dtype=np.float64)
    with pytest.raises(ValueError):
        build_index(vectors)


def test_zero_dimension_reject() -> None:
    vectors = np.empty((3, 0), dtype=np.float32)
    with pytest.raises(ValueError):
        build_index(vectors)


def make_chunk(index: int) -> ChunkRecord:
    return ChunkRecord(
        chunk_id=f"chunk-{index}",
        document_id=f"doc-{index}",
        source_filename=f"DOC-{index}.md",
        page_number=None,
        title=f"title-{index}",
        text=f"text-{index}",
        chunk_index=index,
        token_count=1,
    )


vectors = np.array([[1.0, 0.0], [0.8, 0.6], [0.0, 1.0]], dtype=np.float32,)
query = np.array([[0.0, 1.0]], dtype=np.float32)
chunks = [make_chunk(0), make_chunk(1), make_chunk(2)]

def test_normal_search_index() -> None:
    index = build_index(vectors)
    top_k = 2
    results = search_index(index, query, chunks, top_k)
    assert len(results) == 2
    assert [item.rank for item in results] == [1, 2]
    assert [item.chunk.chunk_id for item in results] == ["chunk-2", "chunk-1"]
    assert results[0].score == pytest.approx(1.0)
    assert results[1].score == pytest.approx(0.6)


def test_top_k_larger_than_index() -> None:
    index = build_index(vectors)
    top_k = 5
    results = search_index(index, query, chunks, top_k)
    chunk_ids = [item.chunk.chunk_id for item in results]
    assert len(results) == 3
    assert chunk_ids == ["chunk-2", "chunk-1", "chunk-0"]
    assert len(set(chunk_ids)) == 3


def test_empty_index() -> None:
    vectors = np.empty((0,2), dtype=np.float32)
    index = build_index(vectors)
    empty_chunks: list[ChunkRecord] = []
    top_k = 2
    result = search_index(index, query, empty_chunks, top_k)
    assert result == []


def test_zero_topk() -> None:
    index = build_index(vectors)
    top_k = 0
    with pytest.raises(ValueError):
        search_index(index, query, chunks, top_k)


def test_one_dimension_query_reject() -> None:
    index = build_index(vectors)
    top_k = 5
    query = np.zeros((2,), dtype=np.float32)
    with pytest.raises(ValueError):
        search_index(index, query, chunks, top_k)


def test_two_row_query_reject() -> None:
    index = build_index(vectors)
    top_k = 5
    query = np.zeros((2,2), dtype=np.float32)
    with pytest.raises(ValueError):
        search_index(index, query, chunks, top_k)


def test_float64_query_reject() -> None:
    index = build_index(vectors)
    top_k = 5
    query = np.zeros((1,2), dtype=np.float64)
    with pytest.raises(ValueError):
        search_index(index, query, chunks, top_k)


def test_wrong_query_dimension_reject() -> None:
    index = build_index(vectors)
    top_k = 5
    query = np.zeros((1,3), dtype=np.float32)
    with pytest.raises(ValueError):
        search_index(index, query, chunks, top_k)


def test_chunk_count_mismatch_reject() -> None:
    index = build_index(vectors)
    top_k = 5
    with pytest.raises(ValueError):
        search_index(index, query, chunks[:2], top_k)


def make_metadata(
    metadata_chunks: list[ChunkRecord],
    dimension: int = 2,
    normalized: bool = True,
    dtype: str = "float32",
) -> FaissIndexMetadata:
    embedding = EmbeddingMetadata(
        model_name="test-model",
        dimension=dimension,
        max_sequence_length=512,
        normalized=normalized,
        dtype=dtype,
    )
    return FaissIndexMetadata(
        embedding=embedding,
        chunks=metadata_chunks,
    )


def test_normal_index_metadata() -> None:
    index = build_index(vectors)
    metadata = make_metadata(chunks)
    result = validate_index_metadata(index, metadata)
    assert result is None


def test_three_index_two_metadata() -> None:
    index = build_index(vectors)
    metadata = make_metadata(chunks[:2])
    with pytest.raises(ValueError):
        validate_index_metadata(index, metadata)


def test_different_dimension_index_metadata() -> None:
    index = build_index(vectors)
    metadata = make_metadata(chunks, dimension=3)
    with pytest.raises(ValueError):
        validate_index_metadata(index, metadata)


def test_not_normalizad_reject() -> None:
    index = build_index(vectors)
    metadata = make_metadata(chunks, normalized=False)
    with pytest.raises(ValueError):
        validate_index_metadata(index, metadata)


def test_wrong_dtype() -> None:
    index = build_index(vectors)
    metadata = make_metadata(chunks, dtype="float64")
    with pytest.raises(ValueError):
        validate_index_metadata(index, metadata)


def test_same_chunks_ids_reject() -> None:
    index = build_index(vectors)
    duplicate_chunks = [make_chunk(0), make_chunk(0), make_chunk(2)]
    metadata = make_metadata(duplicate_chunks)
    with pytest.raises(ValueError):
        validate_index_metadata(index, metadata)


def test_save_metadata_faiss(tmp_path) -> None:
    index = build_index(vectors)
    metadata = make_metadata(chunks)
    index_path = tmp_path / "nested" / "policies.faiss"
    metadata_path = tmp_path / "nested" / "policies.metadata.json"
    save_index_bundle(index, metadata, index_path, metadata_path)

    assert index_path.exists()
    assert metadata_path.exists()
    loaded_index = faiss.read_index(str(index_path))
    loaded_json = json.loads(
        metadata_path.read_text(encoding="utf-8")
    )
    
    assert loaded_index.ntotal == 3
    assert loaded_index.d == 2
    assert loaded_json["schema_version"] == 1
    assert loaded_json["embedding"]["dimension"] == 2
    assert [
        item["chunk_id"] for item in loaded_json["chunks"]
    ] == ["chunk-0", "chunk-1", "chunk-2"]


def test_invalid_metadata_does_not_write_files(tmp_path) -> None:
    index = build_index(vectors)
    metadata = make_metadata(chunks[:2])
    index_path = tmp_path / "nested" / "policies.faiss"
    metadata_path = tmp_path / "nested" / "policies.metadata.json"
    with pytest.raises(ValueError):
        save_index_bundle(index, metadata, index_path, metadata_path)
    
    assert not index_path.exists()
    assert not metadata_path.exists()


def test_load_index_metadata(tmp_path) -> None:
    index = build_index(vectors)
    metadata = make_metadata(chunks)
    index_path = tmp_path / "nested" / "policies.faiss"
    metadata_path = tmp_path / "nested" / "policies.metadata.json"
    save_index_bundle(index, metadata, index_path, metadata_path)
    
    loaded_index, loaded_metadata = load_index_bundle(
        index_path,
        metadata_path,
    )
    assert loaded_index.ntotal == 3
    assert loaded_index.d == 2
    assert isinstance(loaded_metadata, FaissIndexMetadata)
    
    results = search_index(
        loaded_index,
        query,
        loaded_metadata.chunks,
        top_k=2,
    )
    assert [item.chunk.chunk_id for item in results] == ["chunk-2", "chunk-1"]


def test_missing_faiss_file_reject(tmp_path) -> None:
    index_path = tmp_path / "policies.faiss"
    metadata_path = tmp_path / "policies.metadata.json"

    metadata_path.write_text(
        make_metadata(chunks).model_dump_json(),
        encoding="utf-8",
    )
    with pytest.raises(FileNotFoundError):
        load_index_bundle(index_path,metadata_path)


def test_missing_metadata_file_reject(tmp_path) -> None:
    index_path = tmp_path / "policies.faiss"
    metadata_path = tmp_path / "policies.metadata.json"

    faiss.write_index(
        build_index(vectors),
        str(index_path),
    )

    with pytest.raises(FileNotFoundError):
        load_index_bundle(index_path, metadata_path)


def test_delete_one_chunk(tmp_path) -> None:
    index = build_index(vectors)
    metadata = make_metadata(chunks)
    
    index_path = tmp_path / "nested" / "policies.faiss"
    metadata_path = tmp_path / "nested" / "policies.metadata.json"
    save_index_bundle(index, metadata, index_path, metadata_path)

    stored_json = json.loads(
        metadata_path.read_text(encoding="utf-8")
    )
    stored_json["chunks"].pop()
    metadata_path.write_text(
        json.dumps(stored_json, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="index.ntotal"):
        load_index_bundle(index_path, metadata_path)


def test_broken_json_reject(tmp_path) -> None:
    index = build_index(vectors)
    metadata = make_metadata(chunks)
    
    index_path = tmp_path / "nested" / "policies.faiss"
    metadata_path = tmp_path / "nested" / "policies.metadata.json"
    save_index_bundle(index, metadata, index_path, metadata_path)
    metadata_path.write_text(
        '{"schema_version":',
        encoding="utf-8",
    )
    with pytest.raises(ValidationError):
        load_index_bundle(index_path, metadata_path)


def test_index_metric_type() -> None:
    wrong_index = faiss.IndexFlatL2(2)
    wrong_index.add(vectors)
    metadata = make_metadata(chunks)
    with pytest.raises(ValueError):
        validate_index_metadata(wrong_index, metadata)
