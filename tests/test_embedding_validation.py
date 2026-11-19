import pytest
import numpy as np

from app.embeddings.validation import validate_embedding_matrix

CHUNK_IDS = ["chunk-001", "chunk-002", "chunk-003"]

def test_normal() -> None:
    vectors = np.zeros((3, 512), dtype=np.float32)
    validation = validate_embedding_matrix(CHUNK_IDS,vectors, 512)
    assert validation is None


def test_zero_dimension() -> None:
    vectors = np.zeros((3, 512), dtype=np.float32)
    with pytest.raises(ValueError):
        validate_embedding_matrix(CHUNK_IDS,vectors, 0)


def test_one_dimension() -> None:
    vectors = np.zeros((512,), dtype=np.float32)
    with pytest.raises(ValueError):
        validate_embedding_matrix(CHUNK_IDS,vectors, 512)


def test_rejects_wrong_row_count() -> None:
    vectors = np.zeros((2, 512), dtype=np.float32)
    with pytest.raises(ValueError):
        validate_embedding_matrix(CHUNK_IDS,vectors, 512)


def test_rejects_wrong_column_count() -> None:
    vectors = np.zeros((3, 384), dtype=np.float32)
    with pytest.raises(ValueError):
        validate_embedding_matrix(CHUNK_IDS,vectors, 512)