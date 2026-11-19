from hashlib import sha256
from pathlib import Path

import pytest
import numpy as np

from app.services.index_service import IndexService
from app.models.document import DocumentRecord, DocumentCatalog
from app.stores.vector_store import load_index_bundle

class FakeTokenizer:
    def encode(
        self,
        text: str,
        add_special_tokens: bool,
    ) -> list[int]:
        assert add_special_tokens is False
        return [1] * len(text)


class FakeModel:
    tokenizer = FakeTokenizer()
    max_seq_length = 512

    def get_embedding_dimension(self) -> int:
        return 2

    def encode(
        self,
        texts: list[str],
        batch_size: int,
        normalize_embeddings: bool,
        convert_to_numpy: bool,
        show_progress_bar: bool,
    ) -> np.ndarray:
        assert batch_size > 0
        assert normalize_embeddings is True
        assert convert_to_numpy is True
        assert show_progress_bar is False

        vectors = np.zeros(
            (len(texts), 2),
            dtype=np.float32,
        )
        vectors[:, 0] = 1.0
        return vectors


def test_rebuild_index_installs_verified_bundle(
    tmp_path: Path,
) -> None:
    model=FakeModel()

    upload_dir = tmp_path / "uploads"
    index_path = tmp_path / "index" / "policies.faiss"
    metadata_path = tmp_path / "index" / "policies.metadata.json"

    upload_dir.mkdir()

    document_id = "doc-one"
    source_filename = "policy.MD"
    stored_filename = "doc-one.md"
    content = "# 请假制度\n\n员工每年有5天年假。".encode("utf-8")

    stored_path = upload_dir / stored_filename
    stored_path.write_bytes(content)

    document_record = DocumentRecord(
        document_id=document_id,
        source_filename=source_filename,
        stored_filename=stored_filename,
        content_hash=sha256(content).hexdigest(),
        size_bytes=len(content),
    )

    catalog = DocumentCatalog(
        documents=[document_record],
    )

    index_service = IndexService(
        upload_dir=upload_dir,
        index_path=index_path,
        metadata_path=metadata_path,
        model=model,
        model_name="fake-model",
        chunk_size=100,
        chunk_overlap=10,
        batch_size=2,
    )
    result = index_service.rebuild_index(catalog)
    loaded_index, loaded_metadata = load_index_bundle(index_path=index_path, metadata_path=metadata_path)

    assert index_path.is_file()
    assert metadata_path.is_file()

    assert loaded_index.ntotal == len(result.chunks)
    assert loaded_index.ntotal > 0
    assert loaded_metadata == result

    assert all(
        chunk.document_id == document_record.document_id
        for chunk in result.chunks
    )

    assert all(
        chunk.source_filename == source_filename
        for chunk in result.chunks
    )
    temp_index_path = index_path.with_name(
        f"{index_path.name}.tmp"
    )
    temp_metadata_path = metadata_path.with_name(
        f"{metadata_path.name}.tmp"
    )
    index_backup_path = index_path.with_name(
        f"{index_path.name}.bak"
    )
    metadata_backup_path = metadata_path.with_name(
        f"{metadata_path.name}.bak"
    )

    assert not temp_index_path.exists()
    assert not temp_metadata_path.exists()
    assert not index_backup_path.exists()
    assert not metadata_backup_path.exists()


def test_rebuild_index_preserves_old_bundle_when_file_hash_changes(
    tmp_path: Path,
) -> None:
    model=FakeModel()

    upload_dir = tmp_path / "uploads"
    index_path = tmp_path / "index" / "policies.faiss"
    metadata_path = tmp_path / "index" / "policies.metadata.json"

    upload_dir.mkdir()

    document_id = "doc-one"
    source_filename = "policy.MD"
    stored_filename = "doc-one.md"
    content = "# 请假制度\n\n员工每年有5天年假。".encode("utf-8")

    stored_path = upload_dir / stored_filename
    stored_path.write_bytes(content)

    document_record = DocumentRecord(
        document_id=document_id,
        source_filename=source_filename,
        stored_filename=stored_filename,
        content_hash=sha256(content).hexdigest(),
        size_bytes=len(content),
    )

    catalog = DocumentCatalog(
        documents=[document_record],
    )

    index_service = IndexService(
        upload_dir=upload_dir,
        index_path=index_path,
        metadata_path=metadata_path,
        model=model,
        model_name="fake-model",
        chunk_size=100,
        chunk_overlap=10,
        batch_size=2,
    )
    result = index_service.rebuild_index(catalog)

    index_bytes_before = index_path.read_bytes()
    metadata_bytes_before = metadata_path.read_bytes()

    stored_path.write_bytes(b"tampered")

    with pytest.raises(ValueError, match="磁盘文件内容哈希与清单不一致"):
        index_service.rebuild_index(catalog)

    assert index_path.read_bytes() == index_bytes_before
    assert metadata_path.read_bytes() == metadata_bytes_before


def test_switch_restores_old_bundle_when_metadata_replace_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    index_path = tmp_path / "index" / "policies.faiss"
    metadata_path = tmp_path / "index" / "policies.metadata.json"

    temp_index_path = index_path.with_name(
        f"{index_path.name}.tmp"
    )
    temp_metadata_path = metadata_path.with_name(
        f"{metadata_path.name}.tmp"
    )
    index_path.parent.mkdir(parents=True)

    index_path.write_bytes(b"old-index")
    metadata_path.write_bytes(b"old-metadata")
    temp_index_path.write_bytes(b"new-index")
    temp_metadata_path.write_bytes(b"new-metadata")
    service = IndexService(
        upload_dir=tmp_path / "uploads",
        index_path=index_path,
        metadata_path=metadata_path,
        model=None,
        model_name="fake-model",
    )
    original_replace = Path.replace

    def fail_metadata_replace(
        source: Path,
        target: Path,
    ) -> Path:
        if (
            source == temp_metadata_path
            and target == metadata_path
        ):
            raise OSError("模拟元数据切换失败")

        return original_replace(source, target)

    monkeypatch.setattr(
        Path,
        "replace",
        fail_metadata_replace,
    )

    with pytest.raises(
        OSError,
        match="模拟元数据切换失败",
    ):
        service._switch_existing_index_bundle(
            temp_index_path,
            temp_metadata_path,
        )

    assert index_path.read_bytes() == b"old-index"
    assert metadata_path.read_bytes() == b"old-metadata"

    assert not temp_index_path.exists()
    assert not temp_metadata_path.exists()

    index_backup_path = index_path.with_name(
        f"{index_path.name}.bak"
    )
    metadata_backup_path = metadata_path.with_name(
        f"{metadata_path.name}.bak"
    )

    assert not index_backup_path.exists()
    assert not metadata_backup_path.exists()