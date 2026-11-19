from pathlib import Path

import numpy as np
import pytest

from app.models.chunk import ChunkRecord
from app.models.embedding import EmbeddingMetadata
from app.models.retrieval import FaissIndexMetadata, IndexBuildMetadata
from app.services.source_corpus_retriever import (
    SourceCorpusIndexValidationError,
    SourceCorpusRetriever,
    SourceCorpusRetrieverContract,
)
from app.stores.vector_store import build_index, save_index_bundle


DOCUMENT_IDS = tuple(
    f"SYSU-{number:03d}" for number in range(1, 33)
)


class FakeQueryModel:
    def __init__(self, dimension: int = 2) -> None:
        self.dimension = dimension
        self.encoded_query_count = 0

    def get_embedding_dimension(self) -> int:
        return self.dimension

    def encode(
        self,
        texts: list[str],
        *,
        normalize_embeddings: bool,
        convert_to_numpy: bool,
        show_progress_bar: bool,
    ) -> np.ndarray:
        assert normalize_embeddings is True
        assert convert_to_numpy is True
        assert show_progress_bar is False
        self.encoded_query_count += len(texts)
        vectors = np.zeros((len(texts), self.dimension), dtype=np.float32)
        vectors[:, 0] = 1.0
        return vectors


def _contract(**updates) -> SourceCorpusRetrieverContract:
    values = {
        "model_name": "fake-embedding-model",
        "model_revision": "fake-model-v1",
        "corpus_version": "test-source-corpus-v1",
        "document_ids": DOCUMENT_IDS,
        "chunk_count": len(DOCUMENT_IDS),
    }
    values.update(updates)
    return SourceCorpusRetrieverContract(**values)


def _build_metadata(
    *,
    contract: SourceCorpusRetrieverContract,
) -> FaissIndexMetadata:
    chunks = [
        ChunkRecord(
            chunk_id=f"{document_id}-chunk-001",
            document_id=document_id,
            source_filename=f"{document_id}.html",
            page_number=None,
            title=f"来源{document_id}",
            text=(
                "武汉住宿标准和指定酒店证明。"
                if document_id == "SYSU-006"
                else f"来源{document_id}差旅制度正文。"
            ),
            chunk_index=0,
            token_count=10,
            corpus_version=contract.corpus_version,
            source_block_ids=["B001"],
            heading_path=["差旅制度"],
            chunk_strategy=contract.chunk_strategy,
        )
        for document_id in contract.document_ids
    ]
    return FaissIndexMetadata(
        embedding=EmbeddingMetadata(
            model_name=contract.model_name,
            model_revision=contract.model_revision,
            dimension=2,
            max_sequence_length=512,
            normalized=True,
            dtype="float32",
            input_contract_version=(
                contract.embedding_input_contract_version
            ),
        ),
        chunks=chunks,
        build=IndexBuildMetadata(
            embedding_cache_config_fingerprint="a" * 64,
            parser_version=contract.parser_version,
            chunk_strategy_version=contract.chunk_strategy_version,
            chunk_size=500,
            chunk_overlap=100,
            document_count=len(contract.document_ids),
            chunk_count=len(chunks),
            unique_vector_count=len(chunks),
            cache_hit_chunk_count=0,
            cache_miss_chunk_count=len(chunks),
            encoded_unique_chunk_count=len(chunks),
            embedding_call_count=1,
            embedding_batch_count=1,
            cache_entry_count=len(chunks),
            pruned_cache_entry_count=0,
            document_processing_seconds=0,
            cache_read_seconds=0,
            embedding_seconds=0,
            cache_write_seconds=0,
            faiss_build_seconds=0,
            candidate_build_seconds=0,
            vector_matrix_bytes=len(chunks) * 2 * 4,
            estimated_peak_vector_bytes=len(chunks) * 2 * 8,
        ),
    )


def _save_bundle(
    runtime_dir: Path,
    metadata: FaissIndexMetadata,
) -> None:
    vectors = np.zeros((len(metadata.chunks), 2), dtype=np.float32)
    vectors[:, 0] = 1.0
    index = build_index(vectors)
    save_index_bundle(
        index=index,
        metadata=metadata,
        index_path=runtime_dir / "index" / "policies.faiss",
        metadata_path=(
            runtime_dir / "index" / "policies.metadata.json"
        ),
    )


@pytest.fixture
def source_runtime(tmp_path: Path):
    contract = _contract()
    _save_bundle(tmp_path, _build_metadata(contract=contract))
    return tmp_path, contract


def test_loads_verified_bundle_and_runs_controlled_hybrid_retrieval(
    source_runtime,
) -> None:
    runtime_dir, contract = source_runtime
    model = FakeQueryModel()
    retriever = SourceCorpusRetriever.load(
        runtime_dir=runtime_dir,
        model=model,
        contract=contract,
    )

    output = retriever.retrieve_with_trace("武汉住宿标准是多少？")

    assert output.results
    assert output.trace.subqueries
    assert model.encoded_query_count > 0
    assert {
        result.chunk.document_id for result in output.results
    }.issubset(set(DOCUMENT_IDS))


def test_allowed_document_ids_bound_dense_bm25_and_context_expansion(
    source_runtime,
) -> None:
    runtime_dir, contract = source_runtime
    retriever = SourceCorpusRetriever.load(
        runtime_dir=runtime_dir,
        model=FakeQueryModel(),
        contract=contract,
    )

    output = retriever.retrieve_with_trace(
        "武汉住宿标准是多少？",
        allowed_document_ids={"SYSU-006", "SYSU-999"},
    )

    assert output.results
    assert output.trace.allowed_document_ids == ("SYSU-006",)
    assert {
        result.chunk.document_id for result in output.results
    } == {"SYSU-006"}


def test_unknown_or_empty_scope_returns_empty_without_query_embedding(
    source_runtime,
) -> None:
    runtime_dir, contract = source_runtime
    model = FakeQueryModel()
    retriever = SourceCorpusRetriever.load(
        runtime_dir=runtime_dir,
        model=model,
        contract=contract,
    )

    unknown = retriever.retrieve_with_trace(
        "武汉住宿标准是多少？",
        allowed_document_ids={"SYSU-999"},
    )
    empty = retriever.retrieve(
        "武汉住宿标准是多少？",
        allowed_document_ids=set(),
    )

    assert unknown.results == ()
    assert unknown.trace.allowed_document_ids == ()
    assert empty == []
    assert model.encoded_query_count == 0


def test_rejects_query_model_dimension_mismatch(source_runtime) -> None:
    runtime_dir, contract = source_runtime

    with pytest.raises(
        SourceCorpusIndexValidationError,
        match="查询模型维度",
    ):
        SourceCorpusRetriever.load(
            runtime_dir=runtime_dir,
            model=FakeQueryModel(dimension=3),
            contract=contract,
        )


def test_rejects_bundle_that_does_not_match_contract(
    source_runtime,
) -> None:
    runtime_dir, contract = source_runtime
    wrong_contract = _contract(model_revision="different-model-v2")

    with pytest.raises(
        SourceCorpusIndexValidationError,
        match="嵌入模型版本",
    ):
        SourceCorpusRetriever.load(
            runtime_dir=runtime_dir,
            model=FakeQueryModel(),
            contract=wrong_contract,
        )


def test_missing_source_bundle_has_clear_validation_error(
    tmp_path: Path,
) -> None:
    with pytest.raises(
        SourceCorpusIndexValidationError,
        match="不存在、损坏或基础结构无效",
    ):
        SourceCorpusRetriever.load(
            runtime_dir=tmp_path,
            model=FakeQueryModel(),
            contract=_contract(),
        )
