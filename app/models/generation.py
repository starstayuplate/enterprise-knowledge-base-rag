from typing import Literal, Self
from pydantic import BaseModel, Field, model_validator


class Citation(BaseModel):
    evidence_rank: int = Field(ge=1)
    source_filename: str = Field(min_length=1)
    page_number: int | None = Field(default=None, ge=1)
    chunk_id: str = Field(min_length=1)
    snippet: str = Field(min_length=1)
    document_id: str | None = Field(default=None, min_length=1)


class ModelGenerationPayload(BaseModel):
    """模型必须返回的、尚未映射原始证据的结构化结果。"""

    status: Literal["answered", "refused", "conflict"]
    answer: str | None = None
    detail: str | None = None
    citation_ranks: list[int] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_payload_contract(self) -> Self:
        if any(rank < 1 for rank in self.citation_ranks):
            raise ValueError("citation_ranks中的rank必须从1开始")
        if len(set(self.citation_ranks)) != len(self.citation_ranks):
            raise ValueError("citation_ranks不能包含重复rank")

        if self.status == "answered":
            if self.answer is None or not self.answer.strip():
                raise ValueError("answered必须包含非空答案")
            if not self.citation_ranks:
                raise ValueError("answered必须包含引用rank")
            if self.detail is not None:
                raise ValueError("answered的detail必须为空")

        if self.status == "refused":
            if self.answer is not None:
                raise ValueError("refused必须为空答案")
            if self.detail is None or not self.detail.strip():
                raise ValueError("refused必须提供非空detail")

        if self.status == "conflict":
            if self.answer is not None:
                raise ValueError("conflict必须为空答案")
            if len(self.citation_ranks) < 2:
                raise ValueError("conflict必须包含至少两个引用rank")
            if self.detail is None or not self.detail.strip():
                raise ValueError("conflict必须提供非空detail")

        return self


class GenerationResult(BaseModel):
    status: Literal["answered", "refused", "conflict"]
    answer: str | None = None
    citations: list[Citation] = Field(default_factory=list)
    detail: str | None = None

    @model_validator(mode="after")
    def validate_status_contract(self) -> Self:
        evidence_ranks = [
            citation.evidence_rank
            for citation in self.citations
        ]
        if len(set(evidence_ranks)) != len(evidence_ranks):
            raise ValueError("citations不能包含重复的evidence_rank")

        if self.status == "answered":
            if self.answer is None or not self.answer.strip():
                raise ValueError("answered必须包含非空答案")
            if not self.citations:
                raise ValueError("answered必须包含引用证据")
            if self.detail is not None:
                raise ValueError("answered的detail必须为空")

        if self.status == "refused":
            if self.answer is not None:
                raise ValueError("refused必须为空答案")
            if self.detail is None or not self.detail.strip():
                raise ValueError("refused必须提供非空detail")

        if self.status == "conflict":
            if self.answer is not None:
                raise ValueError("conflict必须为空答案")
            if len(self.citations) < 2:
                raise ValueError("conflict必须包含至少两条冲突证据")
            if self.detail is None or not self.detail.strip():
                raise ValueError("conflict必须提供非空detail")

        return self
