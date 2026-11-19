from pathlib import Path

import numpy as np
import pytest

from app.services.source_corpus_index_builder import (
    SOURCE_CHUNK_STRATEGY_VERSION,
    SOURCE_PARSER_VERSION,
    SourceCorpusIndexBuilder,
)
from app.stores.vector_store import load_index_bundle


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FROZEN_CORPUS = PROJECT_ROOT / "demo" / "portfolio-v1" / "source-corpus"


class FakeTokenizer:
    def encode(self, text: str, add_special_tokens: bool) -> list[int]:
        assert add_special_tokens is False
        return list(range(len(text)))


class FakeEmbeddingModel:
    tokenizer = FakeTokenizer()
    max_seq_length = 512

    def __init__(self) -> None:
        self.encoded_text_count = 0

    def get_embedding_dimension(self) -> int:
        return 2

    def encode(
        self,
        texts: list[str],
        batch_size: int,
        normalize_embeddings: bool,
        convert_to_numpy: bool,
        show_progress_bar: bool,
    ) -> np.ndarray:
        assert batch_size > 0
        assert normalize_embeddings is True
        assert convert_to_numpy is True
        assert show_progress_bar is False
        self.encoded_text_count += len(texts)
        vectors = np.zeros((len(texts), 2), dtype=np.float32)
        vectors[:, 0] = 1.0
        return vectors


def _builder(runtime_dir: Path, model: FakeEmbeddingModel):
    return SourceCorpusIndexBuilder(
        corpus_dir=FROZEN_CORPUS,
        runtime_dir=runtime_dir,
        model=model,
        model_name="fake-embedding-model",
        model_revision="fake-model-v1",
    )


def test_builds_separate_verified_source_index_with_fake_model(
    tmp_path: Path,
) -> None:
    legacy_index = tmp_path / "legacy" / "index" / "policies.faiss"
    legacy_index.parent.mkdir(parents=True)
    legacy_index.write_bytes(b"legacy-index-must-not-change")

    model = FakeEmbeddingModel()
    builder = _builder(tmp_path / "source-runtime", model)
    result = builder.build()
    index, loaded = load_index_bundle(
        builder.index_path,
        builder.metadata_path,
    )

    assert legacy_index.read_bytes() == b"legacy-index-must-not-change"
    assert index.ntotal == 501
    assert len(result.chunks) == 501
    assert loaded == result
    assert result.build is not None
    assert result.build.document_count == 32
    assert result.build.chunk_count == 501
    assert result.build.parser_version == SOURCE_PARSER_VERSION
    assert (
        result.build.chunk_strategy_version
        == SOURCE_CHUNK_STRATEGY_VERSION
    )
    assert result.embedding.model_name == "fake-embedding-model"
    assert result.embedding.model_revision == "fake-model-v1"
    assert model.encoded_text_count > 0
    assert builder.embedding_cache_path.is_file()

    for path in (
        builder.index_path.with_name("policies.faiss.tmp"),
        builder.metadata_path.with_name("policies.metadata.json.tmp"),
        builder.index_path.with_name("policies.faiss.bak"),
        builder.metadata_path.with_name("policies.metadata.json.bak"),
    ):
        assert not path.exists()


def test_second_build_reuses_cache_and_replaces_bundle_atomically(
    tmp_path: Path,
) -> None:
    model = FakeEmbeddingModel()
    builder = _builder(tmp_path / "source-runtime", model)

    first = builder.build()
    encoded_after_first = model.encoded_text_count
    second = builder.build()

    assert encoded_after_first > 0
    assert model.encoded_text_count == encoded_after_first
    assert first.build is not None
    assert second.build is not None
    assert second.build.cache_hit_chunk_count == 501
    assert second.build.cache_miss_chunk_count == 0
    assert second.build.embedding_call_count == 0

    index, metadata = load_index_bundle(
        builder.index_path,
        builder.metadata_path,
    )
    assert index.ntotal == 501
    assert metadata == second


def test_rejects_runtime_directory_inside_frozen_corpus() -> None:
    with pytest.raises(ValueError, match="冻结语料目录"):
        _builder(FROZEN_CORPUS / "generated-index", FakeEmbeddingModel())
