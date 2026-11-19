from pydantic import BaseModel, Field


class EmbeddingMetadata(BaseModel):
    model_name: str = Field(min_length=1)
    model_revision: str | None = Field(default=None, min_length=1)
    dimension: int = Field(gt=0)
    max_sequence_length: int = Field(gt=0)
    normalized: bool
    dtype: str = Field(min_length=1)
    input_contract_version: str | None = Field(default=None, min_length=1)
