from pathlib import Path

from app.services.index_service import IndexService
from app.models.document import DocumentCatalog, DocumentRecord
from app.models.retrieval import FaissIndexMetadata
from app.services.document_service import (
    DocumentNotFoundError,
    DocumentService,
)
from threading import RLock
from app.models.policy_metadata import DocumentMetadataRecord


class KnowledgeBaseConsistencyError(RuntimeError):
    """知识库跨存储层回滚失败。"""


class KnowledgeBaseService:
    def __init__(
        self,
        document_service: DocumentService,
        index_service: IndexService,
    ) -> None:
        self._document_service = document_service
        self._index_service = index_service
        self._mutation_lock = RLock()

    def list_documents(self) -> list[DocumentRecord]:
        with self._mutation_lock:
            return self._document_service.list_documents()

    def list_document_metadata(self) -> list[DocumentMetadataRecord]:
        with self._mutation_lock:
            return self._document_service.list_document_metadata()

    def list_queryable_document_ids(self) -> set[str]:
        with self._mutation_lock:
            return self._document_service.list_queryable_document_ids()

    def get_document_file(
        self,
        document_id: str,
    ) -> tuple[DocumentRecord, Path]:
        with self._mutation_lock:
            return self._document_service.get_document_file(document_id)

    def _load_current_catalog(self) -> DocumentCatalog:
        return DocumentCatalog(
            documents=self.list_documents(),
        )

    def _queryable_catalog(
        self,
        catalog: DocumentCatalog,
    ) -> DocumentCatalog:
        queryable_ids = self.list_queryable_document_ids()
        return DocumentCatalog(
            schema_version=catalog.schema_version,
            documents=[
                document
                for document in catalog.documents
                if document.document_id in queryable_ids
            ],
        )

    def rebuild_index(self) -> FaissIndexMetadata:
        with self._mutation_lock:
            catalog = self._load_current_catalog()
            return self._index_service.rebuild_index(
                self._queryable_catalog(catalog)
            )

    def upload_document(
        self,
        filename: str,
        content: bytes,
    ) -> DocumentRecord:
        with self._mutation_lock:
            return self._upload_document_locked(
                filename=filename,
                content=content,
            )

    def _upload_document_locked(
        self,
        filename: str,
        content: bytes,
    ) -> DocumentRecord:
        record = self._document_service.upload_document(
            filename=filename,
            content=content,
        )

        try:
            self.rebuild_index()
        except Exception:
            try:
                self._document_service.delete_document(
                    document_id=record.document_id,
                )
            except Exception as rollback_error:
                raise KnowledgeBaseConsistencyError(
                    "索引重建失败，且新文档回滚失败"
                ) from rollback_error
            raise

        return record

    def _build_deletion_candidate(
        self,
        catalog: DocumentCatalog,
        document_id: str,
    ) -> tuple[DocumentRecord, DocumentCatalog]:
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
            documents=remaining_documents,
        )
        return deleted_record, candidate_catalog


    def delete_document(
        self,
        document_id: str,
    ) -> DocumentRecord:
        with self._mutation_lock:
            return self._delete_document_locked(
                document_id=document_id,
            )


    def _delete_document_locked(
        self,
        document_id: str,
    ) -> DocumentRecord:
        old_catalog = self._load_current_catalog()

        _, candidate_catalog = self._build_deletion_candidate(
            catalog=old_catalog,
            document_id=document_id,
        )

        self._index_service.rebuild_index(
            self._queryable_catalog(candidate_catalog)
        )

        try:
            deleted_record = self._document_service.delete_document(
                document_id=document_id,
            )
        except Exception:
            try:
                self._index_service.rebuild_index(
                    self._queryable_catalog(old_catalog)
                )
            except Exception as rollback_error:
                raise KnowledgeBaseConsistencyError(
                    "文档删除失败，且旧索引恢复失败"
                ) from rollback_error
            raise

        return deleted_record
