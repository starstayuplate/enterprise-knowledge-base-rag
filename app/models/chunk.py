from pydantic import BaseModel, Field


class ChunkRecord(BaseModel):
    chunk_id: str
    document_id: str
    source_filename: str
    page_number: int | None = Field(ge=1)
    title: str
    text: str = Field(min_length=1)
    chunk_index: int = Field(ge=0)
    token_count: int = Field(gt=0)
    corpus_version: str | None = None
    source_block_ids: list[str] = Field(default_factory=list)
    heading_path: list[str] = Field(default_factory=list)
    chunk_strategy: str | None = None
