"""API contract for source-corpus retrieval without answer generation."""

from __future__ import annotations

from datetime import datetime
from typing import Literal, Self

from pydantic import BaseModel, Field, model_validator

from app.models.policy_metadata import PolicyStatus


class SourceRetrievalEvidence(BaseModel):
    rank: int = Field(ge=1)
    score: float
    document_id: str = Field(pattern=r"^SYSU-[0-9]{3}$")
    source_filename: str = Field(min_length=1)
    source_title: str = Field(min_length=1)
    source_url: str = Field(min_length=1, pattern=r"^https?://")
    policy_status: PolicyStatus
    snapshot_at_utc: datetime
    page_number: int | None = Field(default=None, ge=1)
    chunk_id: str = Field(min_length=1)
    source_block_ids: list[str] = Field(min_length=1)
    heading_path: list[str] = Field(default_factory=list)
    snippet: str = Field(min_length=1)


class SourceRetrievalSubqueryTrace(BaseModel):
    query: str = Field(min_length=1)
    dense_chunk_ids: list[str]
    bm25_chunk_ids: list[str]
    fused_chunk_ids: list[str]


class SourceRetrievalTrace(BaseModel):
    allowed_document_ids: list[str] | None
    subqueries: list[SourceRetrievalSubqueryTrace]
    anchor_chunk_ids: list[str]
    table_companion_chunk_ids: list[str]
    enumerated_companion_chunk_ids: list[str]
    context_pack_chunk_ids: list[str]


class SourceRetrievalResponse(BaseModel):
    """Evidence-only response; it must never be mistaken for an answer."""

    status: Literal["evidence_retrieved", "no_evidence"]
    question: str = Field(min_length=1)
    generation_performed: Literal[False] = False
    retrieval_mode: Literal["controlled_hybrid"] = "controlled_hybrid"
    evidence: list[SourceRetrievalEvidence]
    trace: SourceRetrievalTrace

    @model_validator(mode="after")
    def validate_evidence_status(self) -> Self:
        ranks = [item.rank for item in self.evidence]
        if ranks != list(range(1, len(self.evidence) + 1)):
            raise ValueError("来源检索证据rank必须连续且从1开始")
        if self.status == "evidence_retrieved" and not self.evidence:
            raise ValueError("evidence_retrieved必须包含证据")
        if self.status == "no_evidence" and self.evidence:
            raise ValueError("no_evidence不能包含证据")
        return self
