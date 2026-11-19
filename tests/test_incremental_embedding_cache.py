from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

from app.models.chunk import ChunkRecord
from app.models.document import DocumentCatalog, DocumentRecord
from app.models.embedding_cache import EmbeddingCacheConfig
from app.services.index_service import IndexService
from app.stores.vector_store import load_index_bundle


class FakeTokenizer:
    def encode(
        self,
        text: str,
        add_special_tokens: bool,
    ) -> list[int]:
        assert add_special_tokens is False
        return [1] * len(text)


class CountingModel:
    tokenizer = FakeTokenizer()
    max_seq_length = 512

    def __init__(self) -> None:
        self.encode_calls: list[list[str]] = []
        self.fail_next_encode = False

    def get_embedding_dimension(self) -> int:
        return 3

    def encode(
        self,
        texts: list[str],
        batch_size: int,
        normalize_embeddings: bool,
        convert_to_numpy: bool,
        show_progress_bar: bool,
    ) -> np.ndarray:
        if self.fail_next_encode:
            self.fail_next_encode = False
            raise RuntimeError("模拟向量化失败")
        assert batch_size > 0
        assert normalize_embeddings is True
        assert convert_to_numpy is True
        assert show_progress_bar is False
        self.encode_calls.append(list(texts))

        vectors: list[np.ndarray] = []
        for text in texts:
            digest = sha256(text.encode("utf-8")).digest()
            vector = np.asarray(
                [digest[0] + 1, digest[1] + 1, digest[2] + 1],
                dtype=np.float32,
            )
            vector /= np.linalg.norm(vector)
            vectors.append(vector)
        return np.stack(vectors).astype(np.float32)


def write_document(
    upload_dir: Path,
    document_id: str,
    body: str,
) -> DocumentRecord:
    content = f"# {document_id}\n\n{body}".encode("utf-8")
    stored_filename = f"{document_id}.md"
    (upload_dir / stored_filename).write_bytes(content)
    return DocumentRecord(
        document_id=document_id,
        source_filename=f"{document_id}-source.md",
        stored_filename=stored_filename,
        content_hash=sha256(content).hexdigest(),
        size_bytes=len(content),
    )


def make_service(
    tmp_path: Path,
    model: CountingModel,
    parser_version: str = "parser-v1",
) -> IndexService:
    return IndexService(
        upload_dir=tmp_path / "uploads",
        index_path=tmp_path / "index" / "policies.faiss",
        metadata_path=tmp_path / "index" / "policies.metadata.json",
        embedding_cache_path=(
            tmp_path / "index" / "policies.embedding-cache.sqlite3"
        ),
        model=model,
        model_name="counting-model",
        model_revision="local-test-v1",
        embedding_input_contract_version="raw-text-v1",
        parser_version=parser_version,
        chunk_strategy_version="recursive-v1",
        chunk_size=1000,
        chunk_overlap=100,
        batch_size=4,
    )


def test_second_identical_rebuild_reuses_all_vectors(
    tmp_path: Path,
) -> None:
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir()
    model = CountingModel()
    service = make_service(tmp_path, model)
    record = write_document(upload_dir, "doc-one", "员工有五天年假。")
    catalog = DocumentCatalog(documents=[record])

    first = service.rebuild_index(catalog)
    second = service.rebuild_index(catalog)

    assert len(model.encode_calls) == 1
    assert first.build is not None
    assert first.build.cache_miss_chunk_count == 1
    assert first.build.encoded_unique_chunk_count == 1
    assert first.build.embedding_call_count == 1
    assert first.build.embedding_batch_count == 1
    assert second.build is not None
    assert second.build.cache_hit_chunk_count == 1
    assert second.build.cache_miss_chunk_count == 0
    assert second.build.encoded_unique_chunk_count == 0
    assert second.build.embedding_call_count == 0
    assert second.build.embedding_batch_count == 0
    assert second.build.vector_matrix_bytes == 12
    assert second.build.estimated_peak_vector_bytes == 24


def test_add_modify_delete_only_encodes_changed_content(
    tmp_path: Path,
) -> None:
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir()
    model = CountingModel()
    service = make_service(tmp_path, model)
    first_record = write_document(upload_dir, "doc-one", "员工有五天年假。")

    service.rebuild_index(DocumentCatalog(documents=[first_record]))
    second_record = write_document(upload_dir, "doc-two", "差旅需要审批。")
    added = service.rebuild_index(
        DocumentCatalog(documents=[first_record, second_record])
    )

    assert added.build is not None
    assert added.build.cache_hit_chunk_count == 1
    assert added.build.cache_miss_chunk_count == 1
    assert added.build.encoded_unique_chunk_count == 1
    assert len(model.encode_calls) == 2

    modified_record = write_document(
        upload_dir,
        "doc-two",
        "差旅需要提前三天审批。",
    )
    modified = service.rebuild_index(
        DocumentCatalog(documents=[first_record, modified_record])
    )

    assert modified.build is not None
    assert modified.build.cache_hit_chunk_count == 1
    assert modified.build.cache_miss_chunk_count == 1
    assert modified.build.encoded_unique_chunk_count == 1
    assert modified.build.pruned_cache_entry_count == 1
    assert len(model.encode_calls) == 3

    deleted = service.rebuild_index(
        DocumentCatalog(documents=[first_record])
    )
    index, stored_metadata = load_index_bundle(
        tmp_path / "index" / "policies.faiss",
        tmp_path / "index" / "policies.metadata.json",
    )

    assert deleted.build is not None
    assert deleted.build.cache_hit_chunk_count == 1
    assert deleted.build.cache_miss_chunk_count == 0
    assert deleted.build.embedding_call_count == 0
    assert deleted.build.pruned_cache_entry_count == 1
    assert deleted.build.cache_entry_count == 1
    assert len(model.encode_calls) == 3
    assert index.ntotal == 1
    assert {
        chunk.document_id for chunk in stored_metadata.chunks
    } == {"doc-one"}


def test_parser_version_change_invalidates_cache(
    tmp_path: Path,
) -> None:
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir()
    model = CountingModel()
    record = write_document(upload_dir, "doc-one", "员工有五天年假。")
    catalog = DocumentCatalog(documents=[record])

    make_service(tmp_path, model, parser_version="parser-v1").rebuild_index(
        catalog
    )
    changed = make_service(
        tmp_path,
        model,
        parser_version="parser-v2",
    ).rebuild_index(catalog)

    assert len(model.encode_calls) == 2
    assert changed.build is not None
    assert changed.build.cache_hit_chunk_count == 0
    assert changed.build.encoded_unique_chunk_count == 1
    assert changed.build.pruned_cache_entry_count == 1


def test_equal_text_shares_vector_without_merging_source_metadata(
    tmp_path: Path,
) -> None:
    model = CountingModel()
    service = make_service(tmp_path, model)
    chunks = [
        ChunkRecord(
            chunk_id=f"doc-{index}-chunk-000",
            document_id=f"doc-{index}",
            source_filename=f"source-{index}.md",
            page_number=None,
            title=f"title-{index}",
            text="两个来源恰好具有相同正文。",
            chunk_index=0,
            token_count=13,
        )
        for index in (1, 2)
    ]

    index, metadata = service._build_candidate_index(
        chunks=chunks,
        document_count=2,
        document_processing_seconds=0.0,
    )

    assert index.ntotal == 2
    assert metadata.build is not None
    assert metadata.build.unique_vector_count == 1
    assert metadata.build.encoded_unique_chunk_count == 1
    assert [chunk.document_id for chunk in metadata.chunks] == [
        "doc-1",
        "doc-2",
    ]
    assert [chunk.source_filename for chunk in metadata.chunks] == [
        "source-1.md",
        "source-2.md",
    ]


def test_cache_key_uses_content_and_all_vectorization_versions() -> None:
    base = EmbeddingCacheConfig(
        model_name="model",
        model_revision="revision-1",
        dimension=3,
        max_sequence_length=512,
        normalized=True,
        dtype="float32",
        input_contract_version="input-v1",
        parser_version="parser-v1",
        chunk_strategy_version="chunk-v1",
        chunk_size=500,
        chunk_overlap=100,
    )

    assert base.key_for_text("相同正文") == base.key_for_text("相同正文")
    assert base.key_for_text("相同正文") != base.key_for_text("不同正文")
    for field_name, replacement in (
        ("model_revision", "revision-2"),
        ("input_contract_version", "input-v2"),
        ("parser_version", "parser-v2"),
        ("chunk_strategy_version", "chunk-v2"),
        ("chunk_size", 600),
        ("chunk_overlap", 50),
    ):
        changed = base.model_copy(update={field_name: replacement})
        assert changed.key_for_text("相同正文") != base.key_for_text("相同正文")


def test_cache_write_failure_preserves_formal_index_bundle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir()
    model = CountingModel()
    service = make_service(tmp_path, model)
    original_record = write_document(upload_dir, "doc-one", "原始制度内容。")
    service.rebuild_index(DocumentCatalog(documents=[original_record]))
    index_path = tmp_path / "index" / "policies.faiss"
    metadata_path = tmp_path / "index" / "policies.metadata.json"
    old_index_bytes = index_path.read_bytes()
    old_metadata_bytes = metadata_path.read_bytes()

    changed_record = write_document(upload_dir, "doc-one", "修改后的制度内容。")

    def fail_cache_write(*args, **kwargs):
        raise OSError("模拟缓存事务失败")

    monkeypatch.setattr(
        service._embedding_cache,
        "replace_entries",
        fail_cache_write,
    )

    with pytest.raises(OSError, match="模拟缓存事务失败"):
        service.rebuild_index(DocumentCatalog(documents=[changed_record]))

    assert index_path.read_bytes() == old_index_bytes
    assert metadata_path.read_bytes() == old_metadata_bytes
    loaded_index, loaded_metadata = load_index_bundle(
        index_path,
        metadata_path,
    )
    assert loaded_index.ntotal == 1
    assert loaded_metadata.chunks[0].text == "# doc-one\n\n原始制度内容。"


def test_embedding_failure_preserves_formal_index_bundle(
    tmp_path: Path,
) -> None:
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir()
    model = CountingModel()
    service = make_service(tmp_path, model)
    original_record = write_document(upload_dir, "doc-one", "原始制度内容。")
    service.rebuild_index(DocumentCatalog(documents=[original_record]))
    index_path = tmp_path / "index" / "policies.faiss"
    metadata_path = tmp_path / "index" / "policies.metadata.json"
    old_index_bytes = index_path.read_bytes()
    old_metadata_bytes = metadata_path.read_bytes()

    changed_record = write_document(upload_dir, "doc-one", "修改后的制度内容。")
    model.fail_next_encode = True

    with pytest.raises(RuntimeError, match="模拟向量化失败"):
        service.rebuild_index(DocumentCatalog(documents=[changed_record]))

    assert index_path.read_bytes() == old_index_bytes
    assert metadata_path.read_bytes() == old_metadata_bytes
