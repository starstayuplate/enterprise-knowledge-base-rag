from pathlib import Path
import pytest
from pydantic import ValidationError

from app.stores.document_store import (
    load_document_catalog,
    save_document_catalog,
)
from app.models.document import DocumentCatalog, DocumentRecord


def test_missing_catalog_returns_empty_without_writing(
    tmp_path: Path,
) -> None:
    catalog_path = tmp_path / "catalog.json"

    catalog = load_document_catalog(catalog_path)

    assert catalog.documents == []
    assert not catalog_path.exists()


def test_corrupted_catalog_is_rejected(tmp_path: Path) -> None:
    catalog_path = tmp_path / "catalog.json"
    catalog_path.write_text(
        '{"schema_version":',
        encoding="utf-8",
    )

    with pytest.raises(ValidationError):
        load_document_catalog(catalog_path)


def test_save_and_load_catalog_round_trip(tmp_path: Path) -> None:
    catalog_path = tmp_path / "nested" / "catalog.json"
    catalog = DocumentCatalog(
        documents=[
            DocumentRecord(
                document_id="doc-a",
                source_filename="policy.md",
                stored_filename="doc-a.md",
                content_hash="a" * 64,
                size_bytes=4,
            )
        ]
    )

    save_document_catalog(catalog, catalog_path)
    loaded = load_document_catalog(catalog_path)

    assert loaded == catalog


def test_replace_failure_keeps_existing_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    catalog_path = tmp_path / "catalog.json"
    catalog_path.write_text("old catalog", encoding="utf-8")

    def fail_replace(source: Path, target: Path) -> Path:
        raise OSError("模拟替换失败")

    monkeypatch.setattr(Path, "replace", fail_replace)

    with pytest.raises(OSError, match="模拟替换失败"):
        save_document_catalog(DocumentCatalog(), catalog_path)

    assert catalog_path.read_text(encoding="utf-8") == "old catalog"
