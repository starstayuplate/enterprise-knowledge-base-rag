from pathlib import Path

import numpy as np
import pytest

from scripts.build_source_corpus_index import (
    MODEL_NAME,
    main,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FROZEN_CORPUS = PROJECT_ROOT / "demo" / "portfolio-v1" / "source-corpus"


class FakeTokenizer:
    def encode(self, text: str, add_special_tokens: bool) -> list[int]:
        assert add_special_tokens is False
        return list(range(len(text)))


class FakeEmbeddingModel:
    tokenizer = FakeTokenizer()
    max_seq_length = 512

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
        vectors = np.zeros((len(texts), 2), dtype=np.float32)
        vectors[:, 0] = 1.0
        return vectors


def test_command_refuses_to_load_model_without_explicit_flag() -> None:
    called = False

    def forbidden_factory(*args, **kwargs):
        nonlocal called
        called = True
        raise AssertionError("不应加载模型")

    with pytest.raises(SystemExit) as caught:
        main([], model_factory=forbidden_factory)

    assert caught.value.code == 2
    assert called is False


def test_command_uses_local_only_model_and_separate_runtime(
    tmp_path: Path,
) -> None:
    calls = []

    def fake_factory(*args, **kwargs):
        calls.append((args, kwargs))
        return FakeEmbeddingModel()

    report = main(
        [
            "--corpus-dir",
            str(FROZEN_CORPUS),
            "--runtime-dir",
            str(tmp_path / "source-runtime"),
            "--allow-local-embedding-model",
        ],
        model_factory=fake_factory,
    )

    assert calls == [
        (
            (MODEL_NAME,),
            {"device": "cpu", "local_files_only": True},
        )
    ]
    assert report["document_count"] == 32
    assert report["chunk_count"] == 501
    assert report["network_allowed"] is False
    assert Path(str(report["index_path"])).is_file()
    assert Path(str(report["metadata_path"])).is_file()
