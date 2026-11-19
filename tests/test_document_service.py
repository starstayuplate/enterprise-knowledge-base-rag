from pathlib import Path
from hashlib import sha256
from app.services.document_service import DocumentService, DuplicateDocumentError, DocumentNotFoundError
import pytest


def test_list_documents_starts_empty(tmp_path: Path) -> None:
    upload_dir = tmp_path / "uploads"
    catalog_path = tmp_path / "catalog.json"
    service = DocumentService(
        upload_dir=upload_dir,
        catalog_path=catalog_path,
    )

    assert service.list_documents() == []
    assert not upload_dir.exists()
    assert not catalog_path.exists()


def test_upload_document_persists_file_and_catalog(tmp_path) -> None:
    upload_dir = tmp_path / "uploads"
    catalog_path = tmp_path / "catalog.json"
    filename = "policy.MD"
    service = DocumentService(upload_dir=upload_dir, catalog_path=catalog_path)
    content = "# 考勤制度\n\n 每日9点前要打卡。".encode("utf-8")
    record = service.upload_document(filename=filename, content=content)
    stored_path = upload_dir / record.stored_filename
    assert record.source_filename == "policy.MD"
    assert record.size_bytes == len(content)
    assert record.content_hash == sha256(content).hexdigest()
    assert record.document_id.startswith("doc-")
    assert record.stored_filename == record.document_id + ".md"
    assert stored_path.exists() is True
    assert stored_path.read_bytes() == content
    assert service.list_documents() == [record]
    assert catalog_path.exists() is True


def test_get_document_file_returns_catalogued_path(tmp_path: Path) -> None:
    upload_dir = tmp_path / "uploads"
    service = DocumentService(
        upload_dir=upload_dir,
        catalog_path=tmp_path / "catalog.json",
    )
    content = "# 请假制度\n\n年假五天。".encode("utf-8")
    record = service.upload_document("policy.md", content)

    resolved_record, stored_path = service.get_document_file(
        record.document_id
    )

    assert resolved_record == record
    assert stored_path == (upload_dir / record.stored_filename).resolve()
    assert stored_path.read_bytes() == content


def test_get_document_file_rejects_unknown_id(tmp_path: Path) -> None:
    service = DocumentService(
        upload_dir=tmp_path / "uploads",
        catalog_path=tmp_path / "catalog.json",
    )

    with pytest.raises(DocumentNotFoundError, match="文档不存在"):
        service.get_document_file("doc-missing")


def test_upload_rolls_back_files_when_catalog_save_fails(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
    ) -> None:
    upload_dir = tmp_path / "uploads"
    catalog_path = tmp_path / "catalog.json"
    service = DocumentService(upload_dir=upload_dir, catalog_path=catalog_path)
    filename = "policy.MD"
    content = "# 考勤制度\n\n 每日9点前要打卡。".encode("utf-8")
    def fail_save(catalog, path) -> None:
        raise OSError("模拟清单保存失败")

    monkeypatch.setattr(
        "app.services.document_service.save_document_catalog",
        fail_save,
    )
    with pytest.raises(OSError, match="模拟清单保存失败"):
        service.upload_document(
            filename=filename,
            content=content,
        )
    assert upload_dir.exists()
    assert list(upload_dir.iterdir()) == []
    assert not catalog_path.exists()
    assert service.list_documents() == []


def test_upload_rejects_renamed_duplicate_without_writing(tmp_path: Path) -> None:
    filename = "original.md"
    content = "# 考勤制度\n\n 每日9点前要打卡。".encode("utf-8")
    upload_dir = tmp_path / "uploads"
    catalog_path = tmp_path / "catalog.json"
    service = DocumentService(upload_dir=upload_dir, catalog_path=catalog_path)

    first_record = service.upload_document(filename=filename, content=content)

    catalog_bytes_before = catalog_path.read_bytes()
    filenames_before = sorted(
        path.name
        for path in upload_dir.iterdir()
    )
    with pytest.raises(
        DuplicateDocumentError,
        match="文件内容重复",
    ):
        service.upload_document(
            filename="renamed.md",
            content=content,
        )

    catalog_bytes_after = catalog_path.read_bytes()

    assert filenames_before == [first_record.stored_filename]
    filenames_after = sorted(
        path.name
        for path in upload_dir.iterdir()
    )
    assert catalog_bytes_after == catalog_bytes_before
    assert filenames_after == filenames_before


def test_delete_document_removes_only_target_file_and_record(
    tmp_path: Path,
) -> None:
    filename1 = "original1.md"
    content1 = "# 考勤制度\n\n 每日9点前要打卡。".encode("utf-8")
    filename2 = "original2.md"
    content2 = "# 考勤制度\n\n 每日7点前要打卡。".encode("utf-8")
    upload_dir = tmp_path / "uploads"
    catalog_path = tmp_path / "catalog.json"
    service = DocumentService(upload_dir=upload_dir, catalog_path=catalog_path)
    record1 = service.upload_document(filename=filename1, content=content1)
    record2 = service.upload_document(filename=filename2, content=content2)
    stored_path1 = upload_dir / record1.stored_filename
    stored_path2 = upload_dir / record2.stored_filename
    quarantine_path1 = stored_path1.with_name(
        f"{stored_path1.name}.deleting"
    )
    first_delete_record = service.delete_document(record1.document_id)
    assert first_delete_record == record1
    assert not stored_path1.exists()
    assert not quarantine_path1.exists()
    assert stored_path2.read_bytes() == content2
    assert service.list_documents() == [record2]


def test_delete_document_rejects_unknown_id_without_writing(
    tmp_path: Path,
) -> None:
    filename1 = "original1.md"
    content1 = "# 考勤制度\n\n 每日9点前要打卡。".encode("utf-8")
    upload_dir = tmp_path / "uploads"
    catalog_path = tmp_path / "catalog.json"
    service = DocumentService(upload_dir=upload_dir, catalog_path=catalog_path)
    record = service.upload_document(filename=filename1, content=content1)

    stored_path = upload_dir / record.stored_filename
    quarantine_path = stored_path.with_name(
        f"{stored_path.name}.deleting"
    )

    catalog_bytes_before = catalog_path.read_bytes()
    filenames_before = sorted(
        path.name
        for path in upload_dir.iterdir()
    )

    with pytest.raises(DocumentNotFoundError, match="文档不存在"):
        service.delete_document("doc-missing")

    catalog_bytes_after = catalog_path.read_bytes()
    filenames_after = sorted(
        path.name
        for path in upload_dir.iterdir()
    )
    assert catalog_bytes_before == catalog_bytes_after
    assert filenames_before == filenames_after
    assert stored_path.exists()
    assert not quarantine_path.exists()
    assert service.list_documents() == [record]


def test_delete_document_restores_file_when_catalog_save_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    filename1 = "original1.md"
    content1 = "# 考勤制度\n\n 每日9点前要打卡。".encode("utf-8")
    upload_dir = tmp_path / "uploads"
    catalog_path = tmp_path / "catalog.json"
    service = DocumentService(upload_dir=upload_dir, catalog_path=catalog_path)
    record = service.upload_document(filename=filename1, content=content1)
    stored_path = upload_dir / record.stored_filename
    quarantine_path = stored_path.with_name(
        f"{stored_path.name}.deleting"
    )
    catalog_bytes_before = catalog_path.read_bytes()
    filenames_before = sorted(
        path.name
        for path in upload_dir.iterdir()
    )

    def fail_save(catalog, path) -> None:
        raise OSError("模拟清单保存失败")

    monkeypatch.setattr(
        "app.services.document_service.save_document_catalog",
        fail_save,
    )

    with pytest.raises(OSError, match="模拟清单保存失败"):
        service.delete_document(document_id=record.document_id)
    catalog_bytes_after = catalog_path.read_bytes()
    filenames_after = sorted(
        path.name
        for path in upload_dir.iterdir()
    )
    assert catalog_bytes_before == catalog_bytes_after
    assert filenames_before == filenames_after
    assert stored_path.exists()
    assert stored_path.read_bytes() == content1
    assert not quarantine_path.exists()
    assert service.list_documents() == [record]


def test_list_document_metadata_keeps_pdf_record(
    tmp_path: Path,
) -> None:
    service = DocumentService(
        upload_dir=tmp_path / "uploads",
        catalog_path=tmp_path / "catalog.json",
    )
    record = service.upload_document(
        filename="policy.pdf",
        content=b"%PDF-1.4",
    )

    results = service.list_document_metadata()

    assert len(results) == 1
    assert results[0].document_id == record.document_id
    assert results[0].metadata_source == "unavailable"
    assert results[0].policy_id is None


def test_list_document_metadata_fails_if_stored_file_missing(
    tmp_path: Path,
) -> None:
    upload_dir = tmp_path / "uploads"
    service = DocumentService(
        upload_dir=upload_dir,
        catalog_path=tmp_path / "catalog.json",
    )
    service.upload_document(
        filename="first.pdf",
        content=b"%PDF-first",
    )
    second = service.upload_document(
        filename="second.pdf",
        content=b"%PDF-second",
    )

    (upload_dir / second.stored_filename).unlink()

    with pytest.raises(FileNotFoundError):
        service.list_document_metadata()


def test_queryable_document_ids_exclude_disabled_policy(
    tmp_path: Path,
) -> None:
    service = DocumentService(
        upload_dir=tmp_path / "uploads",
        catalog_path=tmp_path / "catalog.json",
    )
    active = service.upload_document(
        filename="DOC-001_active.md",
        content=(
            "---\n"
            "document_id: DOC-001\n"
            "source_filename: DOC-001_active.md\n"
            'version: "1.0"\n'
            'effective_date: "2026-01-01"\n'
            "status: active\n"
            "---\n\n"
            "# 现行制度\n"
        ).encode("utf-8"),
    )
    disabled = service.upload_document(
        filename="DOC-009_old.md",
        content=(
            "---\n"
            "document_id: DOC-009\n"
            "source_filename: DOC-009_old.md\n"
            'version: "3.0"\n'
            'effective_date: "2014-08-01"\n'
            "status: disabled\n"
            "---\n\n"
            "# 已停用制度\n"
        ).encode("utf-8"),
    )
    generic = service.upload_document(
        filename="handbook.pdf",
        content=b"generic-pdf-content",
    )

    assert service.list_queryable_document_ids() == {
        active.document_id,
        generic.document_id,
    }
    assert disabled.document_id not in service.list_queryable_document_ids()
