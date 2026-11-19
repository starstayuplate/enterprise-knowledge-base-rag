import pytest
import numpy as np

from app.models.chunk import ChunkRecord
from app.embeddings.bge_embedder import (
    QUERY_INSTRUCTION,
    encode_chunks,
    encode_query,
)

class FakeModel:
    def __init__(self) -> None:
        self.encode_calls = 0
        self.received_texts = []
        self.received_options = {}

    def get_embedding_dimension(self) -> int:
        return 3

    def encode(self, texts, **options):
        self.encode_calls += 1
        self.received_texts = texts
        self.received_options = options
        return np.ones((len(texts), 3), dtype=np.float64)

chunk1 = ChunkRecord(
    chunk_id="policy-001-chunk-000",
    document_id="policy-001",
    source_filename="制度.pdf",
    page_number=2,
    title="请假管理制度",
    text="员工连续工作满一年后可以享受年假。",
    chunk_index=0,
    token_count=10,
)
chunk2 = ChunkRecord(
    chunk_id="policy-001-chunk-001",
    document_id="policy-001",
    source_filename="制度.pdf",
    page_number=2,
    title="请假管理制度",
    text="员工连续工作满三年后可以享受年假。",
    chunk_index=1,
    token_count=10,
)
chunks = [chunk1, chunk2]
batch_size = 64

def test_normal() -> None:
    fakemodel = FakeModel()
    chunk_ids, vectors = encode_chunks(chunks, fakemodel, batch_size)
    assert chunk_ids == ["policy-001-chunk-000", "policy-001-chunk-001"]
    assert vectors.shape == (2, 3)
    assert vectors.dtype == np.float32
    assert fakemodel.received_texts == ["员工连续工作满一年后可以享受年假。", "员工连续工作满三年后可以享受年假。"]
    assert fakemodel.received_options == {
        "batch_size": batch_size,
        "normalize_embeddings": True,
        "convert_to_numpy": True,
        "show_progress_bar": False,
    }


def test_empty_chunk() -> None:
    chunks = []
    fakemodel = FakeModel()
    chunk_ids, vectors = encode_chunks(chunks, fakemodel, batch_size)
    assert chunk_ids == []
    assert vectors.shape == (0, 3)
    assert vectors.dtype == np.float32
    assert fakemodel.encode_calls == 0


def test_zero_batchsize() -> None:
    batch_size = 0
    fakemodel = FakeModel()
    with pytest.raises(ValueError):
        encode_chunks(chunks, fakemodel, batch_size)
    assert fakemodel.encode_calls == 0


def test_normal_query() -> None:
    query = "  年假有几天？  "
    fakemodel = FakeModel()
    query_vectors = encode_query(query, fakemodel)
    assert fakemodel.received_texts == [
        QUERY_INSTRUCTION + "年假有几天？"]
    assert query_vectors.shape == (1, 3)
    assert query_vectors.dtype == np.float32
    assert fakemodel.encode_calls == 1
    assert fakemodel.received_options == {
        "normalize_embeddings": True,
        "convert_to_numpy": True,
        "show_progress_bar": False,
    }


def test_empty_query() -> None:
    query = ""
    fakemodel = FakeModel()
    with pytest.raises(ValueError):
        encode_query(query, fakemodel)
    assert fakemodel.encode_calls == 0


def test_space_query() -> None:
    query = " "
    fakemodel = FakeModel()
    with pytest.raises(ValueError):
        encode_query(query, fakemodel)
    assert fakemodel.encode_calls == 0
