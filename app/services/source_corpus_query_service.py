"""Expose source-corpus retrieval as an evidence-only query service."""

from __future__ import annotations

import asyncio

from app.models.policy_metadata import DocumentMetadataRecord
from app.models.source_retrieval import (
    SourceRetrievalEvidence,
    SourceRetrievalResponse,
    SourceRetrievalSubqueryTrace,
    SourceRetrievalTrace,
)
from app.services.source_corpus_retriever import SourceCorpusRetriever


class SourceCorpusQueryService:
    def __init__(
        self,
        *,
        retriever: SourceCorpusRetriever,
        metadata: list[DocumentMetadataRecord],
    ) -> None:
        metadata_by_id = {record.document_id: record for record in metadata}
        if len(metadata_by_id) != len(metadata):
            raise ValueError("来源元数据中的文档ID不能重复")
        if not metadata_by_id:
            raise ValueError("来源元数据不能为空")
        for record in metadata:
            required = (
                record.source_title,
                record.source_url,
                record.status,
                record.snapshot_at_utc,
            )
            if any(value is None for value in required):
                raise ValueError("来源元数据缺少可追溯字段")

        self._retriever = retriever
        self._metadata_by_id = metadata_by_id

    async def reply(
        self,
        session_id: str,
        question: str,
        allowed_document_ids: set[str] | None = None,
    ) -> SourceRetrievalResponse:
        del session_id
        output = await asyncio.to_thread(
            self._retriever.retrieve_with_trace,
            question,
            allowed_document_ids,
        )

        evidence: list[SourceRetrievalEvidence] = []
        for result in output.results:
            record = self._metadata_by_id.get(result.chunk.document_id)
            if record is None:
                raise RuntimeError("检索证据缺少对应来源元数据")
            if (
                record.source_title is None
                or record.source_url is None
                or record.status is None
                or record.snapshot_at_utc is None
            ):
                raise RuntimeError("检索证据的来源元数据不完整")
            evidence.append(
                SourceRetrievalEvidence(
                    rank=result.rank,
                    score=result.score,
                    document_id=result.chunk.document_id,
                    source_filename=result.chunk.source_filename,
                    source_title=record.source_title,
                    source_url=record.source_url,
                    policy_status=record.status,
                    snapshot_at_utc=record.snapshot_at_utc,
                    page_number=result.chunk.page_number,
                    chunk_id=result.chunk.chunk_id,
                    source_block_ids=result.chunk.source_block_ids,
                    heading_path=result.chunk.heading_path,
                    snippet=result.chunk.text,
                )
            )

        trace = output.trace
        return SourceRetrievalResponse(
            status=(
                "evidence_retrieved" if evidence else "no_evidence"
            ),
            question=question,
            evidence=evidence,
            trace=SourceRetrievalTrace(
                allowed_document_ids=(
                    list(trace.allowed_document_ids)
                    if trace.allowed_document_ids is not None
                    else None
                ),
                subqueries=[
                    SourceRetrievalSubqueryTrace(
                        query=item.query,
                        dense_chunk_ids=list(item.dense_chunk_ids),
                        bm25_chunk_ids=list(item.bm25_chunk_ids),
                        fused_chunk_ids=list(item.fused_chunk_ids),
                    )
                    for item in trace.subqueries
                ],
                anchor_chunk_ids=list(trace.anchor_chunk_ids),
                table_companion_chunk_ids=list(
                    trace.table_companion_chunk_ids
                ),
                enumerated_companion_chunk_ids=list(
                    trace.enumerated_companion_chunk_ids
                ),
                context_pack_chunk_ids=list(
                    trace.context_pack_chunk_ids
                ),
            ),
        )
