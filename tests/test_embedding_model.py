import pytest
from pydantic import ValidationError

from app.models.embedding import EmbeddingMetadata


def test_normal() -> None:
    data = EmbeddingMetadata(
        model_name='BAAI/bge-small-zh-v1.5',
        dimension=512,
        max_sequence_length=512,
        normalized=True,
        dtype='float32',
    )
    assert data.model_name == 'BAAI/bge-small-zh-v1.5'
    assert data.dimension == 512
    assert data.max_sequence_length == 512
    assert data.normalized is True
    assert data.dtype == 'float32'


def test_reject_empty_model_name() -> None:
    with pytest.raises(ValidationError):
        EmbeddingMetadata(
            model_name='',
            dimension=512,
            max_sequence_length=512,
            normalized=True,
            dtype='float32',
        )


def test_reject_empty_dtype() -> None:
    with pytest.raises(ValidationError):
        EmbeddingMetadata(
            model_name='BAAI/bge-small-zh-v1.5',
            dimension=512,
            max_sequence_length=512,
            normalized=True,
            dtype='',
        )


def test_reject_zero_dimension() -> None:
    with pytest.raises(ValidationError):
        EmbeddingMetadata(
            model_name='BAAI/bge-small-zh-v1.5',
            dimension=0,
            max_sequence_length=512,
            normalized=True,
            dtype='float32',
        )


def test_reject_zero_max_sequence_length() -> None:
    with pytest.raises(ValidationError):
        EmbeddingMetadata(
            model_name='BAAI/bge-small-zh-v1.5',
            dimension=512,
            max_sequence_length=0,
            normalized=True,
            dtype='float32',
        )
