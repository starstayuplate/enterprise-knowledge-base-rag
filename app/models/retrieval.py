from pydantic import BaseModel, Field

from app.models.chunk import ChunkRecord
from app.models.embedding import EmbeddingMetadata


class SearchResult(BaseModel):
    rank: int = Field(ge=1)
    score: float
    chunk: ChunkRecord


class IndexBuildMetadata(BaseModel):
    schema_version: int = Field(default=1, ge=1)
    embedding_cache_config_fingerprint: str = Field(min_length=64, max_length=64)
    parser_version: str = Field(min_length=1)
    chunk_strategy_version: str = Field(min_length=1)
    chunk_size: int = Field(gt=0)
    chunk_overlap: int = Field(ge=0)
    document_count: int = Field(ge=0)
    chunk_count: int = Field(ge=0)
    unique_vector_count: int = Field(ge=0)
    cache_hit_chunk_count: int = Field(ge=0)
    cache_miss_chunk_count: int = Field(ge=0)
    encoded_unique_chunk_count: int = Field(ge=0)
    embedding_call_count: int = Field(ge=0)
    embedding_batch_count: int = Field(ge=0)
    cache_entry_count: int = Field(ge=0)
    pruned_cache_entry_count: int = Field(ge=0)
    document_processing_seconds: float = Field(ge=0)
    cache_read_seconds: float = Field(ge=0)
    embedding_seconds: float = Field(ge=0)
    cache_write_seconds: float = Field(ge=0)
    faiss_build_seconds: float = Field(ge=0)
    candidate_build_seconds: float = Field(ge=0)
    vector_matrix_bytes: int = Field(ge=0)
    estimated_peak_vector_bytes: int = Field(ge=0)


class FaissIndexMetadata(BaseModel):
    schema_version: int = Field(default=1, ge=1)
    embedding: EmbeddingMetadata
    chunks: list[ChunkRecord]
    build: IndexBuildMetadata | None = None
