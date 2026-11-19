from pathlib import Path
from uuid import uuid4

from app.models.document import DocumentRecord, DocumentCatalog
from app.stores.document_store import load_document_catalog, save_document_catalog
from app.documents.validation import validate_content, validate_filename
from app.models.policy_metadata import DocumentMetadataRecord
from app.services.policy_metadata_service import build_document_metadata_record

class DuplicateDocumentError(ValueError):
    """上传内容已经存在于文档清单。"""

class DocumentNotFoundError(LookupError):
    """文档清单中不存在指定的文档。"""

class DocumentService:
    def __init__(
        self,
        upload_dir: Path,
        catalog_path: Path,
    ) -> None:
        self._upload_dir = upload_dir
        self._catalog_path = catalog_path

    def list_documents(self) -> list[DocumentRecord]:
        catalog = load_document_catalog(self._catalog_path)
        return catalog.documents

    def get_document_file(
        self,
        document_id: str,
    ) -> tuple[DocumentRecord, Path]:
        record = next(
            (
                item
                for item in self.list_documents()
                if item.document_id == document_id
            ),
            None,
        )
        if record is None:
            raise DocumentNotFoundError("文档不存在")

        root = self._upload_dir.resolve()
        stored_path = (root / record.stored_filename).resolve()
        try:
            stored_path.relative_to(root)
        except ValueError as error:
            raise ValueError("文档存储路径越界") from error
        if not stored_path.is_file():
            raise FileNotFoundError("服务器存储文件不存在")
        return record, stored_path

    def list_document_metadata(self) -> list[DocumentMetadataRecord]:
        results: list[DocumentMetadataRecord] = []
        for record in self.list_documents():
            stored_path = self._upload_dir / record.stored_filename
            content = stored_path.read_bytes()
            results.append(
                build_document_metadata_record(record, content)
            )
        return results

    def list_queryable_document_ids(self) -> set[str]:
        """Return documents that may participate in ordinary Q&A.

        Files without policy frontmatter remain queryable so that generic PDF,
        DOCX and Markdown uploads keep working.  A declared ``disabled`` status
        is an explicit governance decision and therefore always wins.
        """

        return {
            record.document_id
            for record in self.list_document_metadata()
            if record.status != "disabled"
        }

    def upload_document(
        self,
        filename: str,
        content: bytes,
    ) -> DocumentRecord:
        safe_name = validate_filename(filename=filename)
        content_hash = validate_content(content=content)
        catalog = load_document_catalog(self._catalog_path)
        for existing_record in catalog.documents:
            if existing_record.content_hash == content_hash:
                raise DuplicateDocumentError("文件内容重复")
        document_id = f"doc-{uuid4().hex}"
        suffix = Path(safe_name).suffix.lower()
        stored_filename = document_id + suffix
        record = DocumentRecord(
            document_id=document_id,
            source_filename=safe_name,
            stored_filename=stored_filename,
            content_hash=content_hash,
            size_bytes=len(content),
        )
        candidate_catalog = DocumentCatalog(
            schema_version=catalog.schema_version,
            documents=[*catalog.documents, record],
        )
        self._upload_dir.mkdir(parents=True, exist_ok=True)

        stored_path = self._upload_dir / stored_filename
        temp_path = stored_path.with_name(f"{stored_path.name}.tmp")

        if stored_path.exists() or temp_path.exists():
            raise FileExistsError("服务器存储文件名冲突")

        try:
            temp_path.write_bytes(content)
            temp_path.replace(stored_path)
            save_document_catalog(
                candidate_catalog,
                self._catalog_path,
            )
        except Exception:
            temp_path.unlink(missing_ok=True)
            stored_path.unlink(missing_ok=True)
            raise

        return record
    def delete_document(
        self,
        document_id: str,
    ) -> DocumentRecord:
        catalog = load_document_catalog(self._catalog_path)
        deleted_record: DocumentRecord | None = None
        remaining_documents: list[DocumentRecord] = []
        for document in catalog.documents:
            if document.document_id == document_id:
                deleted_record = document
            else:
                remaining_documents.append(document)
        if deleted_record is None:
            raise DocumentNotFoundError("文档不存在")
        candidate_catalog = DocumentCatalog(
            schema_version=catalog.schema_version,
            documents=remaining_documents
        )
        stored_path = self._upload_dir / deleted_record.stored_filename
        quarantine_path = stored_path.with_name(
            f"{stored_path.name}.deleting"
        )
        if not stored_path.exists():
            raise FileNotFoundError("服务器存储文件不存在")

        if quarantine_path.exists():
            raise FileExistsError("删除隔离文件名冲突")
        stored_path.replace(quarantine_path)
        try:
            save_document_catalog(catalog=candidate_catalog, path=self._catalog_path)
        except Exception:
            quarantine_path.replace(stored_path)
            raise
        quarantine_path.unlink()
        return deleted_record
