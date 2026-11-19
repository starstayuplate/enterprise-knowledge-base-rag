"""Build deterministic, source-traceable chunks from a frozen corpus."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from app.models.chunk import ChunkRecord
from app.services.source_corpus_loader import (
    DEFAULT_CORPUS_VERSION,
    DEFAULT_DOCUMENT_COUNT,
    load_source_corpus_metadata,
)
from app.splitters.structured_chunker import chunk_source_blocks


class SourceCorpusChunkLoadError(ValueError):
    """The source-block file cannot produce trustworthy chunks."""


class _SourceBlock(BaseModel):
    model_config = ConfigDict(extra="ignore")

    block_id: str = Field(pattern=r"^[BP][0-9]{3}$")
    type: Literal["paragraph", "table_row", "pdf_page"]
    text: str
    page_number: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def validate_block_location(self) -> Self:
        if self.type == "pdf_page":
            if not self.block_id.startswith("P") or self.page_number is None:
                raise ValueError("PDF来源块必须包含P前缀ID和页码")
        elif not self.block_id.startswith("B") or self.page_number is not None:
            raise ValueError("HTML来源块必须包含B前缀ID且不能伪造页码")
        return self


def _load_source_blocks(path: Path) -> dict[str, list[_SourceBlock]]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise SourceCorpusChunkLoadError("source-blocks.json无效") from error

    if not isinstance(payload, dict):
        raise SourceCorpusChunkLoadError("来源块根节点必须是对象")

    parsed: dict[str, list[_SourceBlock]] = {}
    try:
        for source_id, raw_blocks in payload.items():
            if not isinstance(source_id, str) or not isinstance(raw_blocks, list):
                raise SourceCorpusChunkLoadError("来源块映射结构无效")
            parsed[source_id] = [
                _SourceBlock.model_validate(block) for block in raw_blocks
            ]
    except ValidationError as error:
        raise SourceCorpusChunkLoadError("来源块字段无效") from error
    return parsed


def load_source_corpus_chunks(
    corpus_dir: Path,
    *,
    tokenizer,
    chunk_size: int = 500,
    chunk_overlap: int = 100,
    expected_corpus_version: str = DEFAULT_CORPUS_VERSION,
    expected_document_count: int = DEFAULT_DOCUMENT_COUNT,
) -> list[ChunkRecord]:
    """Load validated source blocks without creating vectors or an index."""

    metadata = load_source_corpus_metadata(
        corpus_dir,
        expected_corpus_version=expected_corpus_version,
        expected_document_count=expected_document_count,
    )
    blocks_by_source = _load_source_blocks(corpus_dir / "source-blocks.json")
    metadata_ids = {record.document_id for record in metadata}
    if set(blocks_by_source) != metadata_ids:
        raise SourceCorpusChunkLoadError("来源块集合与manifest不匹配")

    chunks: list[ChunkRecord] = []
    for record in metadata:
        blocks = blocks_by_source[record.document_id]
        block_ids = [block.block_id for block in blocks]
        if len(set(block_ids)) != len(block_ids):
            raise SourceCorpusChunkLoadError("同一来源中的块ID重复")
        if not blocks:
            raise SourceCorpusChunkLoadError("来源不能缺少来源块")
        if record.source_title is None or record.version is None:
            raise SourceCorpusChunkLoadError("来源标题或语料版本缺失")

        try:
            source_chunks = chunk_source_blocks(
                corpus_version=record.version,
                source_id=record.document_id,
                source_filename=record.source_filename,
                title=record.source_title,
                blocks=[block.model_dump() for block in blocks],
                tokenizer=tokenizer,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
        except ValueError as error:
            raise SourceCorpusChunkLoadError(
                f"来源{record.document_id}无法生成检索记录"
            ) from error
        if not source_chunks:
            raise SourceCorpusChunkLoadError("来源没有非空可检索内容")
        chunks.extend(source_chunks)

    chunk_ids = [chunk.chunk_id for chunk in chunks]
    if len(set(chunk_ids)) != len(chunk_ids):
        raise SourceCorpusChunkLoadError("生成的检索记录ID重复")
    if {chunk.document_id for chunk in chunks} != metadata_ids:
        raise SourceCorpusChunkLoadError("生成的检索记录未覆盖全部来源")
    return chunks
