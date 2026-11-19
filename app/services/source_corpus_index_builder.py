"""Build a separate FAISS bundle for the frozen source corpus."""

from __future__ import annotations

from pathlib import Path
from time import perf_counter

from app.models.retrieval import FaissIndexMetadata
from app.services.index_service import IndexService
from app.services.source_corpus_chunk_loader import load_source_corpus_chunks


SOURCE_PARSER_VERSION = "source-corpus-loader-v1"
SOURCE_CHUNK_STRATEGY_VERSION = "structure-first-v1"
SOURCE_EMBEDDING_INPUT_CONTRACT_VERSION = "raw-chunk-text-v1"


class SourceCorpusIndexBuilder:
    """Build source-corpus artifacts without touching the upload index."""

    def __init__(
        self,
        *,
        corpus_dir: Path,
        runtime_dir: Path,
        model,
        model_name: str,
        model_revision: str,
        chunk_size: int = 500,
        chunk_overlap: int = 100,
        batch_size: int = 4,
    ) -> None:
        resolved_corpus = corpus_dir.resolve()
        resolved_runtime = runtime_dir.resolve()
        try:
            resolved_runtime.relative_to(resolved_corpus)
        except ValueError:
            pass
        else:
            raise ValueError("索引运行目录不能位于冻结语料目录内")

        self._corpus_dir = resolved_corpus
        self._runtime_dir = resolved_runtime
        self._model = model
        self._chunk_size = chunk_size
        self._chunk_overlap = chunk_overlap
        self.index_path = resolved_runtime / "index" / "policies.faiss"
        self.metadata_path = (
            resolved_runtime / "index" / "policies.metadata.json"
        )
        self.embedding_cache_path = (
            resolved_runtime
            / "index"
            / "policies.embedding-cache.sqlite3"
        )
        self._index_service = IndexService(
            upload_dir=resolved_corpus,
            index_path=self.index_path,
            metadata_path=self.metadata_path,
            model=model,
            model_name=model_name,
            embedding_cache_path=self.embedding_cache_path,
            model_revision=model_revision,
            embedding_input_contract_version=(
                SOURCE_EMBEDDING_INPUT_CONTRACT_VERSION
            ),
            parser_version=SOURCE_PARSER_VERSION,
            chunk_strategy_version=SOURCE_CHUNK_STRATEGY_VERSION,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            batch_size=batch_size,
        )

    def build(self) -> FaissIndexMetadata:
        started_at = perf_counter()
        chunks = load_source_corpus_chunks(
            self._corpus_dir,
            tokenizer=self._model.tokenizer,
            chunk_size=self._chunk_size,
            chunk_overlap=self._chunk_overlap,
        )
        processing_seconds = perf_counter() - started_at
        document_count = len({chunk.document_id for chunk in chunks})
        return self._index_service.rebuild_prebuilt_chunks(
            chunks=chunks,
            document_count=document_count,
            document_processing_seconds=processing_seconds,
        )
