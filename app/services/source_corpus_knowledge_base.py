"""Read-only knowledge-base facade for a frozen source corpus."""

from pathlib import Path

from app.models.document import DocumentRecord
from app.models.policy_metadata import DocumentMetadataRecord
from app.services.source_corpus_loader import load_source_corpus_metadata


class ReadOnlyKnowledgeBaseError(RuntimeError):
    """A mutation was attempted against the frozen source corpus."""


class SourceCorpusKnowledgeBaseService:
    def __init__(self, corpus_dir: Path) -> None:
        self._corpus_dir = corpus_dir
        self._metadata = tuple(load_source_corpus_metadata(corpus_dir))

    def list_documents(self) -> list[DocumentRecord]:
        return [
            DocumentRecord(
                document_id=record.document_id,
                source_filename=record.source_filename,
                stored_filename=record.stored_filename,
                content_hash=record.content_hash,
                size_bytes=record.size_bytes,
            )
            for record in self._metadata
        ]

    def list_document_metadata(self) -> list[DocumentMetadataRecord]:
        return [record.model_copy(deep=True) for record in self._metadata]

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
            from app.services.document_service import DocumentNotFoundError

            raise DocumentNotFoundError("文档不存在")
        root = (self._corpus_dir / "inputs").resolve()
        stored_path = (root / record.stored_filename).resolve()
        try:
            stored_path.relative_to(root)
        except ValueError as error:
            raise ValueError("文档存储路径越界") from error
        if not stored_path.is_file():
            raise FileNotFoundError("服务器存储文件不存在")
        return record, stored_path

    def upload_document(self, filename: str, content: bytes) -> DocumentRecord:
        del filename, content
        raise ReadOnlyKnowledgeBaseError("来源语料模式不允许上传文档")

    def delete_document(self, document_id: str) -> DocumentRecord:
        del document_id
        raise ReadOnlyKnowledgeBaseError("来源语料模式不允许删除文档")

    def rebuild_index(self):
        raise ReadOnlyKnowledgeBaseError("来源语料模式尚未接入正式索引")
