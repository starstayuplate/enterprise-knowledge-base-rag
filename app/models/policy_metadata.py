"""只读制度元数据接口的数据契约。"""
from pydantic import BaseModel, Field, model_validator
from typing import Literal, Self
from datetime import date, datetime

from app.models.document import DocumentRecord


PolicyStatus = Literal[
    "active",
    "disabled",
    "historical",
    "validity_unknown",
]

MetadataSource = Literal[
    "frontmatter",
    "corpus_manifest",
    "unavailable",
]

# Policy metadata：区分存储记录与文档声明的制度元数据。
class DeclaredPolicyMetadata(BaseModel):
    document_id: str = Field(
        pattern=r"^DOC-[0-9]{3}$"
    )
    source_filename: str = Field(min_length=1)
    version: str = Field(min_length=1)
    status: Literal["active", "disabled"]
    effective_date: date


class DocumentMetadataRecord(DocumentRecord):
    policy_id: str | None = Field(
        default=None,
        pattern=r"^DOC-[0-9]{3}$",
    )
    version: str | None = Field(
        default=None,
        min_length=1,
    )
    status: PolicyStatus | None = None
    effective_date: date | None = None
    metadata_source: MetadataSource
    source_title: str | None = Field(default=None, min_length=1)
    source_url: str | None = Field(
        default=None,
        min_length=1,
        pattern=r"^https?://",
    )
    snapshot_at_utc: datetime | None = None

    @model_validator(mode="after")
    def validate_metadata_state(self) -> Self:
        policy_values = (
            self.policy_id,
            self.version,
            self.status,
            self.effective_date,
        )

        if self.metadata_source == "frontmatter":
            if any(value is None for value in policy_values):
                raise ValueError("frontmatter元数据必须完整")
            if self.status not in {"active", "disabled"}:
                raise ValueError("frontmatter只接受active或disabled状态")

        if self.metadata_source == "corpus_manifest":
            required_values = (
                self.version,
                self.status,
                self.source_title,
                self.source_url,
                self.snapshot_at_utc,
            )
            if any(value is None for value in required_values):
                raise ValueError("corpus_manifest来源信息必须完整")
            if self.status == "active" and self.effective_date is None:
                raise ValueError("active语料必须声明生效日期")

        if self.metadata_source == "unavailable":
            unavailable_values = (
                *policy_values,
                self.source_title,
                self.source_url,
                self.snapshot_at_utc,
            )
            if any(value is not None for value in unavailable_values):
                raise ValueError("unavailable不能包含制度元数据")

        return self
