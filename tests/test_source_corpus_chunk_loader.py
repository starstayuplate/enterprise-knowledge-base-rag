from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

import pytest

from app.services.source_corpus_chunk_loader import (
    SourceCorpusChunkLoadError,
    load_source_corpus_chunks,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FROZEN_CORPUS = PROJECT_ROOT / "demo" / "portfolio-v1" / "source-corpus"


class CharacterTokenizer:
    def encode(self, text: str, add_special_tokens: bool) -> list[int]:
        assert add_special_tokens is False
        return list(range(len(text)))


TOKENIZER = CharacterTokenizer()


def _write_small_corpus(root: Path) -> dict:
    inputs = root / "inputs"
    inputs.mkdir(parents=True)
    documents = []
    source_blocks = {}
    for number in range(1, 3):
        source_id = f"SYSU-{number:03d}"
        content = f"# 来源{number}\n\n正文。\n".encode("utf-8")
        input_path = inputs / f"{source_id}.md"
        input_path.write_bytes(content)
        documents.append(
            {
                "source_id": source_id,
                "title": f"来源{number}",
                "url": f"https://example.edu/{source_id}",
                "policy_status": (
                    "historical_2022_not_current"
                    if number == 1
                    else "public_guidance_as_fetched_effective_date_unknown"
                ),
                "input_path": f"inputs/{source_id}.md",
                "input_sha256": sha256(content).hexdigest(),
                "effective_date": None,
            }
        )
        source_blocks[source_id] = [
            {
                "block_id": "B001",
                "type": "paragraph",
                "text": f"来源{number}的正文。",
            }
        ]
    manifest = {
        "corpus_version": "test-corpus-v1",
        "collected_at_utc": "2026-10-15T10:58:15+00:00",
        "original_source_count": 2,
        "source_documents": documents,
    }
    (root / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False),
        encoding="utf-8",
    )
    (root / "source-blocks.json").write_text(
        json.dumps(source_blocks, ensure_ascii=False),
        encoding="utf-8",
    )
    return source_blocks


def _load_small_corpus(root: Path):
    return load_source_corpus_chunks(
        root,
        tokenizer=TOKENIZER,
        expected_corpus_version="test-corpus-v1",
        expected_document_count=2,
    )


def _replace_blocks(root: Path, payload: dict) -> None:
    (root / "source-blocks.json").write_text(
        json.dumps(payload, ensure_ascii=False),
        encoding="utf-8",
    )


def test_loads_traceable_chunks_for_all_32_sources() -> None:
    chunks = load_source_corpus_chunks(
        FROZEN_CORPUS,
        tokenizer=TOKENIZER,
    )

    assert len(chunks) > 32
    assert len({chunk.chunk_id for chunk in chunks}) == len(chunks)
    assert {chunk.document_id for chunk in chunks} == {
        f"SYSU-{number:03d}" for number in range(1, 33)
    }

    lodging = next(
        chunk
        for chunk in chunks
        if chunk.document_id == "SYSU-006"
        and "B004" in chunk.source_block_ids
    )
    assert lodging.chunk_id.startswith("SYSU-006-B004-part-")
    assert lodging.source_filename == "SYSU-006.md"
    assert lodging.title == "住宿费标准表"
    assert lodging.page_number is None
    assert lodging.corpus_version == "travel-policy-corpus"
    assert lodging.chunk_strategy == "structure_first_v1"

    pdf_page = next(
        chunk
        for chunk in chunks
        if chunk.document_id == "SYSU-004"
        and chunk.source_block_ids == ["P002"]
    )
    assert pdf_page.source_filename == "SYSU-004.md"
    assert pdf_page.page_number == 2


def test_same_input_produces_stable_chunk_records() -> None:
    first = load_source_corpus_chunks(FROZEN_CORPUS, tokenizer=TOKENIZER)
    second = load_source_corpus_chunks(FROZEN_CORPUS, tokenizer=TOKENIZER)

    assert first == second


def test_rejects_source_block_key_mismatch(tmp_path: Path) -> None:
    blocks = _write_small_corpus(tmp_path)
    changed = deepcopy(blocks)
    changed.pop("SYSU-002")
    _replace_blocks(tmp_path, changed)

    with pytest.raises(SourceCorpusChunkLoadError, match="manifest不匹配"):
        _load_small_corpus(tmp_path)


def test_rejects_duplicate_block_ids(tmp_path: Path) -> None:
    blocks = _write_small_corpus(tmp_path)
    changed = deepcopy(blocks)
    changed["SYSU-001"].append(changed["SYSU-001"][0])
    _replace_blocks(tmp_path, changed)

    with pytest.raises(SourceCorpusChunkLoadError, match="块ID重复"):
        _load_small_corpus(tmp_path)


def test_rejects_html_block_with_fake_page_number(tmp_path: Path) -> None:
    blocks = _write_small_corpus(tmp_path)
    changed = deepcopy(blocks)
    changed["SYSU-001"][0]["page_number"] = 1
    _replace_blocks(tmp_path, changed)

    with pytest.raises(SourceCorpusChunkLoadError, match="字段无效"):
        _load_small_corpus(tmp_path)


def test_rejects_pdf_block_without_page_number(tmp_path: Path) -> None:
    blocks = _write_small_corpus(tmp_path)
    changed = deepcopy(blocks)
    changed["SYSU-001"][0] = {
        "block_id": "P001",
        "type": "pdf_page",
        "text": "PDF正文",
    }
    _replace_blocks(tmp_path, changed)

    with pytest.raises(SourceCorpusChunkLoadError, match="字段无效"):
        _load_small_corpus(tmp_path)
