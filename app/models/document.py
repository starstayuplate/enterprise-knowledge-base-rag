from typing import Self
from pathlib import Path
from pydantic import (
    BaseModel,
    Field,
    field_validator,
    model_validator,
)

class ParsedDocument(BaseModel):
    document_id: str
    source_filename: str
    page_number: int | None
    title: str
    text: str
    content_hash: str = Field(
        min_length=64,
        max_length=64,
        pattern=r"^[0-9a-f]{64}$",
    )


class DocumentRecord(BaseModel):
    document_id: str = Field(min_length=1)
    source_filename: str = Field(min_length=1)
    stored_filename: str = Field(min_length=1)
    content_hash: str = Field(
        min_length=64,
        max_length=64,
        pattern=r"^[0-9a-f]{64}$",
    )
    size_bytes: int = Field(gt=0)

    @field_validator(
        "source_filename",
        "stored_filename",
    )
    @classmethod
    def validate_plain_filenames(
        cls,
        filename: str,
    ) -> str:
        safe_name = Path(filename).name

        if filename != safe_name or filename in {".", ".."}:
            raise ValueError("文档文件名不能包含路径")

        return filename

    @model_validator(mode="after")
    def validate_storage_identity(self) -> Self:
        suffix = Path(self.source_filename).suffix.lower()
        expected_stored_filename = (
            f"{self.document_id}{suffix}"
        )

        if self.stored_filename != expected_stored_filename:
            raise ValueError(
                "stored_filename必须由document_id和小写后缀组成"
            )

        return self


class DocumentCatalog(BaseModel):
    schema_version: int = Field(default=1, ge=1)
    documents: list[DocumentRecord] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_unique_documents(self) -> Self:
        seen_document_ids: set[str] = set()
        seen_hashes: set[str] = set()
        seen_stored_filenames: set[str] = set()

        for document in self.documents:
            if document.document_id in seen_document_ids:
                raise ValueError("documents中的document_id不能重复")

            if document.content_hash in seen_hashes:
                raise ValueError("documents中的content_hash不能重复")

            if document.stored_filename in seen_stored_filenames:
                raise ValueError("documents中的stored_filename不能重复")

            seen_document_ids.add(document.document_id)
            seen_hashes.add(document.content_hash)
            seen_stored_filenames.add(document.stored_filename)

        return self