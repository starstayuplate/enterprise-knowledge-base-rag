from pathlib import Path
from hashlib import sha256
from time import perf_counter

import numpy as np

from app.models.document import (
    DocumentCatalog,
    DocumentRecord,
    ParsedDocument,
)
from app.models.retrieval import FaissIndexMetadata, IndexBuildMetadata
from app.parsers.document_parser import parse_document
from app.models.chunk import ChunkRecord
from app.splitters.document_chunker import chunk_document

import faiss

from app.embeddings.bge_embedder import encode_chunks
from app.embeddings.embedding_cache import EmbeddingCache
from app.embeddings.validation import validate_embedding_matrix
from app.models.embedding_cache import EmbeddingCacheConfig
from app.models.embedding import EmbeddingMetadata
from app.stores.vector_store import (
    build_index,
    validate_index_metadata,
    load_index_bundle,
    save_index_bundle,
)


class IndexService:
    def __init__(
        self,
        upload_dir: Path,
        index_path: Path,
        metadata_path: Path,
        model,
        model_name: str,
        chunk_size: int = 500,
        chunk_overlap: int = 100,
        batch_size: int = 4,
        embedding_cache_path: Path | None = None,
        model_revision: str = "unversioned-local-model",
        embedding_input_contract_version: str = "raw-chunk-text-v1",
        parser_version: str = "document-parser-v1",
        chunk_strategy_version: str = "recursive-character-v1",
    ) -> None:
        self._upload_dir = upload_dir
        self._index_path = index_path
        self._metadata_path = metadata_path
        self._model = model
        self._model_name = model_name
        self._chunk_size = chunk_size
        self._chunk_overlap = chunk_overlap
        self._batch_size = batch_size
        self._model_revision = model_revision
        self._embedding_input_contract_version = (
            embedding_input_contract_version
        )
        self._parser_version = parser_version
        self._chunk_strategy_version = chunk_strategy_version
        cache_path = embedding_cache_path or metadata_path.with_name(
            f"{metadata_path.stem}.embedding-cache.sqlite3"
        )
        self._embedding_cache = EmbeddingCache(cache_path)

        if chunk_size <= 0:
            raise ValueError("chunk_size必须大于0")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap必须大于等于0且小于chunk_size")
        if batch_size <= 0:
            raise ValueError("batch_size必须大于0")
        version_values = (
            model_revision,
            embedding_input_contract_version,
            parser_version,
            chunk_strategy_version,
        )
        if any(not value.strip() for value in version_values):
            raise ValueError("索引版本配置不能为空")

    def _parse_verified_document(
        self,
        record: DocumentRecord,
    ) -> list[ParsedDocument]:
        stored_path = self._upload_dir / record.stored_filename

        if not stored_path.is_file():
            raise FileNotFoundError("服务器存储文件不存在")

        actual_hash = sha256(
            stored_path.read_bytes()
        ).hexdigest()

        if actual_hash != record.content_hash:
            raise ValueError("磁盘文件内容哈希与清单不一致")

        parsed_documents = parse_document(
            path=stored_path,
            document_id=record.document_id,
        )

        display_documents: list[ParsedDocument] = []

        for document in parsed_documents:
            display_document = document.model_copy(
                update={
                    "source_filename": record.source_filename,
                }
            )
            display_documents.append(display_document)

        return display_documents

    def _collect_verified_chunks(
        self,
        catalog: DocumentCatalog,
    ) -> list[ChunkRecord]:
        all_chunks: list[ChunkRecord] = []
        for record in catalog.documents:
            document_units = self._parse_verified_document(record)
            document_chunks = chunk_document(
                document_units=document_units,
                tokenizer=self._model.tokenizer,
                chunk_size=self._chunk_size,
                chunk_overlap=self._chunk_overlap,
            )
            all_chunks.extend(document_chunks)
        return all_chunks

    def _embedding_cache_config(self) -> EmbeddingCacheConfig:
        return EmbeddingCacheConfig(
            model_name=self._model_name,
            model_revision=self._model_revision,
            dimension=self._model.get_embedding_dimension(),
            max_sequence_length=self._model.max_seq_length,
            normalized=True,
            dtype="float32",
            input_contract_version=self._embedding_input_contract_version,
            parser_version=self._parser_version,
            chunk_strategy_version=self._chunk_strategy_version,
            chunk_size=self._chunk_size,
            chunk_overlap=self._chunk_overlap,
        )

    def _build_candidate_index(
        self,
        chunks: list[ChunkRecord],
        document_count: int,
        document_processing_seconds: float,
    ) -> tuple[faiss.IndexFlatIP, FaissIndexMetadata]:
        candidate_started_at = perf_counter()
        cache_config = self._embedding_cache_config()
        cache_keys = [
            cache_config.key_for_text(chunk.text)
            for chunk in chunks
        ]

        cache_read_started_at = perf_counter()
        cached_vectors = self._embedding_cache.load_many(
            cache_keys=cache_keys,
            dimension=cache_config.dimension,
        )
        cache_read_seconds = perf_counter() - cache_read_started_at

        missing_key_to_chunk: dict[str, ChunkRecord] = {}
        for cache_key, chunk in zip(cache_keys, chunks):
            if cache_key not in cached_vectors:
                missing_key_to_chunk.setdefault(cache_key, chunk)

        embedding_started_at = perf_counter()
        embedding_call_count = 0
        if missing_key_to_chunk:
            embedding_call_count = 1
            missing_keys = list(missing_key_to_chunk)
            missing_chunks = [
                missing_key_to_chunk[cache_key]
                for cache_key in missing_keys
            ]
            encoded_chunk_ids, encoded_vectors = encode_chunks(
                chunks=missing_chunks,
                model=self._model,
                batch_size=self._batch_size,
            )
            expected_chunk_ids = [
                chunk.chunk_id
                for chunk in missing_chunks
            ]
            if encoded_chunk_ids != expected_chunk_ids:
                raise ValueError("新增向量行与chunk元数据顺序不一致")
            encoded_by_key = {
                cache_key: encoded_vectors[position]
                for position, cache_key in enumerate(missing_keys)
            }
        else:
            encoded_by_key = {}
        embedding_seconds = perf_counter() - embedding_started_at

        current_vectors_by_key = {
            **cached_vectors,
            **encoded_by_key,
        }
        metadata_chunk_ids = [chunk.chunk_id for chunk in chunks]
        if chunks:
            vectors = np.stack(
                [current_vectors_by_key[cache_key] for cache_key in cache_keys]
            ).astype(np.float32, copy=False)
        else:
            vectors = np.empty(
                (0, cache_config.dimension),
                dtype=np.float32,
            )
        validate_embedding_matrix(
            metadata_chunk_ids,
            vectors,
            cache_config.dimension,
        )

        cache_write_started_at = perf_counter()
        cache_write_result = self._embedding_cache.replace_entries(
            entries=current_vectors_by_key,
            build_manifest={
                "config": cache_config.model_dump(mode="json"),
                "config_fingerprint": cache_config.fingerprint(),
                "document_count": document_count,
                "chunk_count": len(chunks),
                "unique_vector_count": len(current_vectors_by_key),
            },
        )
        cache_write_seconds = perf_counter() - cache_write_started_at

        faiss_started_at = perf_counter()
        candidate_index = build_index(vectors)
        faiss_build_seconds = perf_counter() - faiss_started_at
        embedding_metadata = EmbeddingMetadata(
            model_name=self._model_name,
            model_revision=self._model_revision,
            dimension=cache_config.dimension,
            max_sequence_length=cache_config.max_sequence_length,
            normalized=True,
            dtype=str(vectors.dtype),
            input_contract_version=self._embedding_input_contract_version,
        )
        cache_hit_chunk_count = sum(
            cache_key in cached_vectors
            for cache_key in cache_keys
        )
        unique_vector_bytes = sum(
            vector.nbytes
            for vector in current_vectors_by_key.values()
        )
        build_metadata = IndexBuildMetadata(
            embedding_cache_config_fingerprint=cache_config.fingerprint(),
            parser_version=self._parser_version,
            chunk_strategy_version=self._chunk_strategy_version,
            chunk_size=self._chunk_size,
            chunk_overlap=self._chunk_overlap,
            document_count=document_count,
            chunk_count=len(chunks),
            unique_vector_count=len(current_vectors_by_key),
            cache_hit_chunk_count=cache_hit_chunk_count,
            cache_miss_chunk_count=len(chunks) - cache_hit_chunk_count,
            encoded_unique_chunk_count=len(encoded_by_key),
            embedding_call_count=embedding_call_count,
            embedding_batch_count=(
                (
                    len(encoded_by_key) + self._batch_size - 1
                )
                // self._batch_size
            ),
            cache_entry_count=cache_write_result.entry_count,
            pruned_cache_entry_count=(
                cache_write_result.pruned_entry_count
            ),
            document_processing_seconds=document_processing_seconds,
            cache_read_seconds=cache_read_seconds,
            embedding_seconds=embedding_seconds,
            cache_write_seconds=cache_write_seconds,
            faiss_build_seconds=faiss_build_seconds,
            candidate_build_seconds=(
                perf_counter() - candidate_started_at
            ),
            vector_matrix_bytes=int(vectors.nbytes),
            estimated_peak_vector_bytes=(
                int(vectors.nbytes) + int(unique_vector_bytes)
            ),
        )
        candidate_metadata = FaissIndexMetadata(
            embedding=embedding_metadata,
            chunks=chunks,
            build=build_metadata,
        )
        validate_index_metadata(index=candidate_index, metadata=candidate_metadata)
        return candidate_index, candidate_metadata

    def _save_and_verify_candidate(
        self,
        candidate_index: faiss.IndexFlatIP,
        candidate_metadata: FaissIndexMetadata,
    ) -> tuple[Path, Path]:
        temp_index_path = self._index_path.with_name(
            f"{self._index_path.name}.tmp"
        )
        temp_metadata_path = self._metadata_path.with_name(
            f"{self._metadata_path.name}.tmp"
        )
        if temp_index_path.exists() or temp_metadata_path.exists():
            raise FileExistsError("临时候选索引文件冲突")
        try:
            save_index_bundle(
                candidate_index,
                candidate_metadata,
                temp_index_path,
                temp_metadata_path,
            )
            load_index_bundle(
                temp_index_path,
                temp_metadata_path,
            )
        except Exception:
            temp_index_path.unlink(missing_ok=True)
            temp_metadata_path.unlink(missing_ok=True)
            raise

        return temp_index_path, temp_metadata_path

    def _switch_existing_index_bundle(
        self,
        temp_index_path: Path,
        temp_metadata_path: Path,
    ) -> None:
        index_backup_path = self._index_path.with_name(
            f"{self._index_path.name}.bak"
        )
        metadata_backup_path = self._metadata_path.with_name(
            f"{self._metadata_path.name}.bak"
        )
        if not temp_index_path.is_file() or not temp_metadata_path.is_file():
            raise FileNotFoundError("临时候选索引文件不完整")
        if not self._index_path.is_file() or not self._metadata_path.is_file():
            raise FileNotFoundError("正式索引文件不完整")
        if index_backup_path.exists() or metadata_backup_path.exists():
            raise FileExistsError("索引备份文件冲突")

        self._index_path.replace(index_backup_path)
        try:
            self._metadata_path.replace(metadata_backup_path)
        except Exception:
            index_backup_path.replace(self._index_path)
            raise

        try:
            temp_index_path.replace(self._index_path)
            temp_metadata_path.replace(self._metadata_path)
        except Exception:
            self._index_path.unlink(missing_ok=True)
            self._metadata_path.unlink(missing_ok=True)

            index_backup_path.replace(self._index_path)
            metadata_backup_path.replace(self._metadata_path)

            temp_index_path.unlink(missing_ok=True)
            temp_metadata_path.unlink(missing_ok=True)
            raise

        index_backup_path.unlink()
        metadata_backup_path.unlink()

    def _install_initial_index_bundle(
        self,
        temp_index_path: Path,
        temp_metadata_path: Path,
    ) -> None:
        if not temp_index_path.is_file() or not temp_metadata_path.is_file():
            raise FileNotFoundError("临时候选索引文件不完整")
        if self._index_path.exists() or self._metadata_path.exists():
            raise FileExistsError("正式索引路径已被占用")
        try:
            temp_index_path.replace(self._index_path)
            temp_metadata_path.replace(self._metadata_path)
        except Exception:
            self._index_path.unlink(missing_ok=True)
            self._metadata_path.unlink(missing_ok=True)
            temp_index_path.unlink(missing_ok=True)
            temp_metadata_path.unlink(missing_ok=True)
            raise

    def _activate_candidate_bundle(
        self,
        temp_index_path: Path,
        temp_metadata_path: Path,
    ) -> None:
        if self._index_path.is_file() and self._metadata_path.is_file():
            self._switch_existing_index_bundle(temp_index_path, temp_metadata_path)
        elif not self._index_path.exists() and not self._metadata_path.exists():
            self._install_initial_index_bundle(temp_index_path, temp_metadata_path)
        else:
            temp_index_path.unlink(missing_ok=True)
            temp_metadata_path.unlink(missing_ok=True)
            raise ValueError("正式索引文件不完整")

    def rebuild_index(
        self,
        catalog: DocumentCatalog,
    ) -> FaissIndexMetadata:
        processing_started_at = perf_counter()
        chunks = self._collect_verified_chunks(catalog)
        document_processing_seconds = perf_counter() - processing_started_at
        return self.rebuild_prebuilt_chunks(
            chunks=chunks,
            document_count=len(catalog.documents),
            document_processing_seconds=document_processing_seconds,
        )

    def rebuild_prebuilt_chunks(
        self,
        *,
        chunks: list[ChunkRecord],
        document_count: int,
        document_processing_seconds: float,
    ) -> FaissIndexMetadata:
        """Atomically build an index from already validated chunks."""

        if document_count < 0:
            raise ValueError("document_count不能小于0")
        if document_processing_seconds < 0:
            raise ValueError("document_processing_seconds不能小于0")
        if len({chunk.chunk_id for chunk in chunks}) != len(chunks):
            raise ValueError("预构建chunks中的chunk_id不能重复")
        document_ids = {chunk.document_id for chunk in chunks}
        if len(document_ids) > document_count:
            raise ValueError("chunks中的文档数超过document_count")

        candidate_index, candidate_metadata = (
            self._build_candidate_index(
                chunks,
                document_count=document_count,
                document_processing_seconds=document_processing_seconds,
            )
        )
        temp_index_path, temp_metadata_path = (
            self._save_and_verify_candidate(
                candidate_index,
                candidate_metadata,
            )
        )
        try:
            self._activate_candidate_bundle(
                temp_index_path,
                temp_metadata_path,
            )
        except Exception:
            temp_index_path.unlink(missing_ok=True)
            temp_metadata_path.unlink(missing_ok=True)
            raise
        return candidate_metadata
