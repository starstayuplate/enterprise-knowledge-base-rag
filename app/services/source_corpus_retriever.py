"""Load and query the separately built, frozen source-corpus index."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from app.models.retrieval import FaissIndexMetadata, SearchResult
from app.retrieval.bm25_retriever import BM25Retriever
from app.retrieval.controlled_hybrid_retriever import (
    ControlledHybridRetriever,
    ControlledRetrievalConfig,
    ControlledRetrievalOutput,
)
from app.retrieval.retriever import FaissRetriever
from app.services.source_corpus_index_builder import (
    SOURCE_CHUNK_STRATEGY_VERSION,
    SOURCE_EMBEDDING_INPUT_CONTRACT_VERSION,
    SOURCE_PARSER_VERSION,
)
from app.services.source_corpus_loader import (
    DEFAULT_CORPUS_VERSION,
    DEFAULT_DOCUMENT_COUNT,
)
from app.stores.vector_store import load_index_bundle


SOURCE_EMBEDDING_MODEL_NAME = "BAAI/bge-small-zh-v1.5"
SOURCE_EMBEDDING_MODEL_REVISION = (
    "bge-small-zh-v1.5-local-bundle-v1"
)
SOURCE_CHUNK_STRATEGY = "structure_first_v1"
SOURCE_CHUNK_COUNT = 501
SOURCE_DENSE_CANDIDATE_K = 20
SOURCE_BM25_CANDIDATE_K = 20


class SourceCorpusIndexValidationError(ValueError):
    """The source index does not satisfy its frozen runtime contract."""


def _default_document_ids() -> tuple[str, ...]:
    return tuple(
        f"SYSU-{number:03d}"
        for number in range(1, DEFAULT_DOCUMENT_COUNT + 1)
    )


@dataclass(frozen=True, slots=True)
class SourceCorpusRetrieverContract:
    """Expected identity of a source-corpus index bundle."""

    model_name: str = SOURCE_EMBEDDING_MODEL_NAME
    model_revision: str = SOURCE_EMBEDDING_MODEL_REVISION
    embedding_input_contract_version: str = (
        SOURCE_EMBEDDING_INPUT_CONTRACT_VERSION
    )
    corpus_version: str = DEFAULT_CORPUS_VERSION
    document_ids: tuple[str, ...] = _default_document_ids()
    chunk_count: int = SOURCE_CHUNK_COUNT
    parser_version: str = SOURCE_PARSER_VERSION
    chunk_strategy_version: str = SOURCE_CHUNK_STRATEGY_VERSION
    chunk_strategy: str = SOURCE_CHUNK_STRATEGY

    def __post_init__(self) -> None:
        text_values = (
            self.model_name,
            self.model_revision,
            self.embedding_input_contract_version,
            self.corpus_version,
            self.parser_version,
            self.chunk_strategy_version,
            self.chunk_strategy,
        )
        if any(not value.strip() for value in text_values):
            raise ValueError("来源索引契约字段不能为空")
        if not self.document_ids:
            raise ValueError("来源索引契约必须包含文档ID")
        if len(set(self.document_ids)) != len(self.document_ids):
            raise ValueError("来源索引契约中的文档ID不能重复")
        if any(not document_id.strip() for document_id in self.document_ids):
            raise ValueError("来源索引契约中的文档ID不能为空")
        if self.chunk_count <= 0:
            raise ValueError("来源索引契约中的切片数必须大于0")


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise SourceCorpusIndexValidationError(message)


def _validate_bundle(
    *,
    index,
    metadata: FaissIndexMetadata,
    model,
    contract: SourceCorpusRetrieverContract,
) -> None:
    embedding = metadata.embedding
    _require(
        embedding.model_name == contract.model_name,
        "来源索引的嵌入模型名称不匹配",
    )
    _require(
        embedding.model_revision == contract.model_revision,
        "来源索引的嵌入模型版本不匹配",
    )
    _require(
        embedding.input_contract_version
        == contract.embedding_input_contract_version,
        "来源索引的嵌入输入契约不匹配",
    )

    model_dimension = model.get_embedding_dimension()
    _require(
        isinstance(model_dimension, int) and model_dimension > 0,
        "查询模型返回了无效向量维度",
    )
    _require(
        embedding.dimension == model_dimension == index.d,
        "查询模型维度与来源索引不匹配",
    )

    chunks = metadata.chunks
    _require(
        len(chunks) == contract.chunk_count,
        "来源索引的切片数量不匹配",
    )
    _require(
        {chunk.document_id for chunk in chunks}
        == set(contract.document_ids),
        "来源索引的文档ID集合不匹配",
    )
    _require(
        {chunk.corpus_version for chunk in chunks}
        == {contract.corpus_version},
        "来源索引的语料版本不匹配",
    )
    _require(
        {chunk.chunk_strategy for chunk in chunks}
        == {contract.chunk_strategy},
        "来源索引的切片策略标识不匹配",
    )

    build = metadata.build
    _require(build is not None, "来源索引缺少构建元数据")
    assert build is not None
    _require(
        build.parser_version == contract.parser_version,
        "来源索引的解析器版本不匹配",
    )
    _require(
        build.chunk_strategy_version == contract.chunk_strategy_version,
        "来源索引的切片策略版本不匹配",
    )
    _require(
        build.document_count == len(contract.document_ids),
        "来源索引构建记录中的文档数量不匹配",
    )
    _require(
        build.chunk_count == contract.chunk_count,
        "来源索引构建记录中的切片数量不匹配",
    )


class SourceCorpusRetriever:
    """Read-only, contract-checked facade over controlled hybrid retrieval."""

    def __init__(
        self,
        *,
        retriever: ControlledHybridRetriever,
        document_ids: tuple[str, ...],
    ) -> None:
        self._retriever = retriever
        self._document_ids = frozenset(document_ids)

    @classmethod
    def load(
        cls,
        *,
        runtime_dir: Path,
        model,
        contract: SourceCorpusRetrieverContract | None = None,
    ) -> "SourceCorpusRetriever":
        resolved_contract = contract or SourceCorpusRetrieverContract()
        index_path = runtime_dir / "index" / "policies.faiss"
        metadata_path = (
            runtime_dir / "index" / "policies.metadata.json"
        )
        try:
            index, metadata = load_index_bundle(
                index_path=index_path,
                metadata_path=metadata_path,
            )
        except (OSError, ValueError) as error:
            raise SourceCorpusIndexValidationError(
                "来源索引包不存在、损坏或基础结构无效"
            ) from error

        _validate_bundle(
            index=index,
            metadata=metadata,
            model=model,
            contract=resolved_contract,
        )
        chunks = metadata.chunks
        dense_retriever = FaissRetriever(
            model=model,
            index=index,
            chunks=chunks,
            top_k=SOURCE_DENSE_CANDIDATE_K,
        )
        bm25_retriever = BM25Retriever(
            chunks=chunks,
            top_k=SOURCE_BM25_CANDIDATE_K,
        )
        controlled_retriever = ControlledHybridRetriever(
            dense_retriever=dense_retriever,
            bm25_retriever=bm25_retriever,
            all_chunks=chunks,
            config=ControlledRetrievalConfig(),
        )
        return cls(
            retriever=controlled_retriever,
            document_ids=resolved_contract.document_ids,
        )

    def _bounded_scope(
        self,
        allowed_document_ids: set[str] | None,
    ) -> set[str] | None:
        if allowed_document_ids is None:
            return None
        return set(allowed_document_ids) & self._document_ids

    def retrieve(
        self,
        question: str,
        allowed_document_ids: set[str] | None = None,
    ) -> list[SearchResult]:
        return self._retriever.retrieve(
            question=question,
            allowed_document_ids=self._bounded_scope(
                allowed_document_ids
            ),
        )

    def retrieve_with_trace(
        self,
        question: str,
        allowed_document_ids: set[str] | None = None,
    ) -> ControlledRetrievalOutput:
        return self._retriever.retrieve_with_trace(
            question=question,
            allowed_document_ids=self._bounded_scope(
                allowed_document_ids
            ),
        )
