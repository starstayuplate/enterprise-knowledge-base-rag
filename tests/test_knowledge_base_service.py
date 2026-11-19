from pathlib import Path
import pytest

from app.services.document_service import DocumentService
from app.services.knowledge_base_service import KnowledgeBaseService

class RecordingIndexService:
    def __init__(self) -> None:
        self.catalogs = []

    def rebuild_index(self, catalog):
        self.catalogs.append(catalog)
        return None


def test_upload_document_rebuilds_index_with_new_catalog(
    tmp_path: Path,
) -> None:
    upload_dir = tmp_path / "uploads"
    catalog_path = tmp_path / "catalog.json"

    document_service = DocumentService(
        upload_dir=upload_dir,
        catalog_path=catalog_path,
    )
    recording_index_service = RecordingIndexService()
    knowledge_service = KnowledgeBaseService(
        document_service=document_service,
        index_service=recording_index_service,
    )

    content = "# 考勤制度\n\n 每日9点前要打卡。".encode("utf-8")
    record = knowledge_service.upload_document(
        filename="policy.md",
        content=content,
    )
    assert knowledge_service.list_documents() == [record]
    assert (upload_dir / record.stored_filename).read_bytes() == content
    assert len(recording_index_service.catalogs) == 1
    assert recording_index_service.catalogs[0].documents == [record]


class FailingIndexService:
    def rebuild_index(self, catalog):
        raise OSError("模拟索引重建失败")


def test_upload_document_rolls_back_when_index_rebuild_fails(
    tmp_path: Path,
) -> None:
    upload_dir = tmp_path / "uploads"
    catalog_path = tmp_path / "catalog.json"

    document_service = DocumentService(
        upload_dir=upload_dir,
        catalog_path=catalog_path,
    )
    recording_index_service = FailingIndexService()
    knowledge_service = KnowledgeBaseService(
        document_service=document_service,
        index_service=recording_index_service,
    )
    content = "# 考勤制度\n\n 每日9点前要打卡。".encode("utf-8")
    with pytest.raises(OSError, match="模拟索引重建失败"):
        knowledge_service.upload_document(
            filename="policy.md",
            content=content,
        )
    assert knowledge_service.list_documents() == []
    assert catalog_path.exists()
    assert upload_dir.exists()
    assert list(upload_dir.iterdir()) == []


def test_rebuild_index_excludes_disabled_policy_but_keeps_catalog(
    tmp_path: Path,
) -> None:
    upload_dir = tmp_path / "uploads"
    document_service = DocumentService(
        upload_dir=upload_dir,
        catalog_path=tmp_path / "catalog.json",
    )
    recording_index_service = RecordingIndexService()
    service = KnowledgeBaseService(
        document_service=document_service,
        index_service=recording_index_service,
    )
    active = document_service.upload_document(
        filename="DOC-001_active.md",
        content=(
            "---\n"
            "document_id: DOC-001\n"
            "source_filename: DOC-001_active.md\n"
            'version: "1.0"\n'
            'effective_date: "2026-01-01"\n'
            "status: active\n"
            "---\n\n# 现行制度\n"
        ).encode("utf-8"),
    )
    disabled = document_service.upload_document(
        filename="DOC-009_old.md",
        content=(
            "---\n"
            "document_id: DOC-009\n"
            "source_filename: DOC-009_old.md\n"
            'version: "3.0"\n'
            'effective_date: "2014-08-01"\n'
            "status: disabled\n"
            "---\n\n# 已停用制度\n"
        ).encode("utf-8"),
    )

    service.rebuild_index()

    assert service.list_documents() == [active, disabled]
    assert recording_index_service.catalogs[-1].documents == [active]
    assert service.list_queryable_document_ids() == {active.document_id}


def test_delete_document_rebuilds_index_without_deleted_document(
    tmp_path: Path,
) -> None:
    upload_dir = tmp_path / "uploads"
    catalog_path = tmp_path / "catalog.json"

    document_service = DocumentService(
        upload_dir=upload_dir,
        catalog_path=catalog_path,
    )
    recording_index_service = RecordingIndexService()
    knowledge_service = KnowledgeBaseService(
        document_service=document_service,
        index_service=recording_index_service,
    )
    content1 = "# 考勤制度\n\n 每日9点前要打卡。".encode("utf-8")
    content2 = "# 考勤制度\n\n 每日10点前要打卡。".encode("utf-8")

    record1 = knowledge_service.upload_document(
                filename="policy1.md",
                content=content1,
            )
    record2 = knowledge_service.upload_document(
                filename="policy2.md",
                content=content2,
            )
    stored_path1 = upload_dir / record1.stored_filename
    stored_path2 = upload_dir / record2.stored_filename

    deleted_record = knowledge_service.delete_document(
        document_id=record1.document_id,
    )
    assert deleted_record == record1
    assert knowledge_service.list_documents() == [record2]

    assert not stored_path1.exists()
    assert stored_path2.read_bytes() == content2

    assert len(recording_index_service.catalogs) == 3
    assert recording_index_service.catalogs[-1].documents == [record2]


def test_delete_document_preserves_old_data_when_index_rebuild_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    upload_dir = tmp_path / "uploads"
    catalog_path = tmp_path / "catalog.json"

    document_service = DocumentService(
        upload_dir=upload_dir,
        catalog_path=catalog_path,
    )
    recording_index_service = RecordingIndexService()
    knowledge_service = KnowledgeBaseService(
        document_service=document_service,
        index_service=recording_index_service,
    )
    content = "# 考勤制度\n\n 每日9点前要打卡。".encode("utf-8")
    record = knowledge_service.upload_document(
                filename="policy1.md",
                content=content,
            )
    stored_path = upload_dir / record.stored_filename
    catalog_bytes_before = catalog_path.read_bytes()
    filenames_before = sorted(
        path.name for path in upload_dir.iterdir()
    )

    def fail_rebuild(catalog) -> None:
        raise OSError("模拟候选索引构建失败")

    monkeypatch.setattr(
        recording_index_service,
        "rebuild_index",
        fail_rebuild,
    )
    with pytest.raises(
        OSError,
        match="模拟候选索引构建失败",
    ):
        knowledge_service.delete_document(
            document_id=record.document_id,
        )

    assert catalog_path.read_bytes() == catalog_bytes_before
    assert sorted(path.name for path in upload_dir.iterdir()) == filenames_before
    assert stored_path.read_bytes() == content
    assert knowledge_service.list_documents() == [record]


def test_delete_document_restores_old_index_when_document_delete_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    upload_dir = tmp_path / "uploads"
    catalog_path = tmp_path / "catalog.json"

    document_service = DocumentService(
        upload_dir=upload_dir,
        catalog_path=catalog_path,
    )
    recording_index_service = RecordingIndexService()
    knowledge_service = KnowledgeBaseService(
        document_service=document_service,
        index_service=recording_index_service,
    )
    content = "# 考勤制度\n\n 每日9点前要打卡。".encode("utf-8")
    record = knowledge_service.upload_document(
                filename="policy1.md",
                content=content,
            )

    stored_path = upload_dir / record.stored_filename
    catalog_bytes_before = catalog_path.read_bytes()

    def fail_delete(document_id: str) -> None:
        raise OSError("模拟文档删除失败")

    monkeypatch.setattr(
        document_service,
        "delete_document",
        fail_delete,
    )
    with pytest.raises(
        OSError,
        match="模拟文档删除失败",
    ):
        knowledge_service.delete_document(
            document_id=record.document_id,
        )
    assert recording_index_service.catalogs[-2].documents == []
    assert recording_index_service.catalogs[-1].documents == [record]
    assert catalog_path.read_bytes() == catalog_bytes_before
    assert stored_path.read_bytes() == content
    assert knowledge_service.list_documents() == [record]
