"""Build the frozen source-corpus index with an explicitly approved local model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Callable

from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.services.source_corpus_index_builder import SourceCorpusIndexBuilder


DEFAULT_CORPUS_DIR = ROOT / "demo" / "portfolio-v1" / "source-corpus"
DEFAULT_RUNTIME_DIR = ROOT / ".runtime" / "source-corpus"
MODEL_NAME = "BAAI/bge-small-zh-v1.5"
MODEL_REVISION = "bge-small-zh-v1.5-local-bundle-v1"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus-dir", type=Path, default=DEFAULT_CORPUS_DIR)
    parser.add_argument("--runtime-dir", type=Path, default=DEFAULT_RUNTIME_DIR)
    parser.add_argument(
        "--allow-local-embedding-model",
        action="store_true",
        help="明确允许本次进程加载本地BGE嵌入模型",
    )
    return parser


def build_source_index(
    *,
    corpus_dir: Path,
    runtime_dir: Path,
    model_factory: Callable[..., object] = SentenceTransformer,
) -> dict[str, object]:
    model = model_factory(
        MODEL_NAME,
        device="cpu",
        local_files_only=True,
    )
    builder = SourceCorpusIndexBuilder(
        corpus_dir=corpus_dir,
        runtime_dir=runtime_dir,
        model=model,
        model_name=MODEL_NAME,
        model_revision=MODEL_REVISION,
    )
    metadata = builder.build()
    if metadata.build is None:
        raise RuntimeError("来源语料索引缺少构建元数据")
    return {
        "corpus_version": metadata.chunks[0].corpus_version,
        "document_count": metadata.build.document_count,
        "chunk_count": metadata.build.chunk_count,
        "embedding_model": metadata.embedding.model_name,
        "embedding_model_revision": metadata.embedding.model_revision,
        "index_path": str(builder.index_path),
        "metadata_path": str(builder.metadata_path),
        "network_allowed": False,
    }


def main(
    argv: list[str] | None = None,
    *,
    model_factory: Callable[..., object] = SentenceTransformer,
) -> dict[str, object]:
    parser = _parser()
    args = parser.parse_args(argv)
    if not args.allow_local_embedding_model:
        parser.error(
            "必须显式传入--allow-local-embedding-model，"
            "确认本次允许加载本地嵌入模型"
        )
    report = build_source_index(
        corpus_dir=args.corpus_dir,
        runtime_dir=args.runtime_dir,
        model_factory=model_factory,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report


if __name__ == "__main__":
    main()
