import json
from hashlib import sha256

from pydantic import BaseModel, Field, model_validator


class EmbeddingCacheConfig(BaseModel):
    schema_version: int = Field(default=1, ge=1)
    model_name: str = Field(min_length=1)
    model_revision: str = Field(min_length=1)
    dimension: int = Field(gt=0)
    max_sequence_length: int = Field(gt=0)
    normalized: bool
    dtype: str = Field(min_length=1)
    input_contract_version: str = Field(min_length=1)
    parser_version: str = Field(min_length=1)
    chunk_strategy_version: str = Field(min_length=1)
    chunk_size: int = Field(gt=0)
    chunk_overlap: int = Field(ge=0)

    @model_validator(mode="after")
    def validate_chunk_window(self) -> "EmbeddingCacheConfig":
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap必须小于chunk_size")
        return self

    def canonical_json(self) -> str:
        return json.dumps(
            self.model_dump(mode="json"),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )

    def fingerprint(self) -> str:
        return sha256(self.canonical_json().encode("utf-8")).hexdigest()

    def key_for_text(self, text: str) -> str:
        if not text:
            raise ValueError("缓存切片正文不能为空")
        payload = f"{self.fingerprint()}\n{text}".encode("utf-8")
        return sha256(payload).hexdigest()
