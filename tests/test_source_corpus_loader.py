from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

import pytest

from app.services.source_corpus_loader import (
    SourceCorpusLoadError,
    load_source_corpus_metadata,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FROZEN_CORPUS = PROJECT_ROOT / "demo" / "portfolio-v1" / "source-corpus"


def _write_small_corpus(root: Path) -> dict:
    inputs = root / "inputs"
    inputs.mkdir(parents=True)
    documents = []
    for number in range(1, 3):
        source_id = f"SYSU-{number:03d}"
        content = f"# {source_id}\n\n公开来源快照。\n".encode("utf-8")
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
    payload = {
        "corpus_version": "test-corpus-v1",
        "collected_at_utc": "2026-10-15T10:58:15+00:00",
        "original_source_count": 2,
        "source_documents": documents,
    }
    (root / "manifest.json").write_text(
        json.dumps(payload, ensure_ascii=False),
        encoding="utf-8",
    )
    return payload


def _replace_manifest(root: Path, payload: dict) -> None:
    (root / "manifest.json").write_text(
        json.dumps(payload, ensure_ascii=False),
        encoding="utf-8",
    )


def _load_small_corpus(root: Path):
    return load_source_corpus_metadata(
        root,
        expected_corpus_version="test-corpus-v1",
        expected_document_count=2,
    )


def test_loads_frozen_32_source_manifest() -> None:
    records = load_source_corpus_metadata(FROZEN_CORPUS)

    assert len(records) == 32
    assert {record.document_id for record in records} == {
        f"SYSU-{number:03d}" for number in range(1, 33)
    }
    assert sum(record.status == "historical" for record in records) == 2
    assert sum(record.status == "validity_unknown" for record in records) == 30

    lodging = next(
        record for record in records if record.document_id == "SYSU-006"
    )
    assert lodging.source_filename == "SYSU-006.md"
    assert lodging.version == "travel-policy-corpus"
    assert lodging.status == "validity_unknown"
    assert lodging.source_title == "住宿费标准表"
    assert lodging.effective_date is None
    assert lodging.metadata_source == "corpus_manifest"
    assert lodging.source_url.startswith("https://iaccounting.sysu.edu.cn/")
    assert lodging.snapshot_at_utc is not None


def test_rejects_input_hash_mismatch(tmp_path: Path) -> None:
    payload = _write_small_corpus(tmp_path)
    changed = deepcopy(payload)
    changed["source_documents"][0]["input_sha256"] = "0" * 64
    _replace_manifest(tmp_path, changed)

    with pytest.raises(SourceCorpusLoadError, match="哈希不匹配"):
        _load_small_corpus(tmp_path)


def test_rejects_unknown_source_status(tmp_path: Path) -> None:
    payload = _write_small_corpus(tmp_path)
    changed = deepcopy(payload)
    changed["source_documents"][1]["policy_status"] = "assume_current"
    _replace_manifest(tmp_path, changed)

    with pytest.raises(SourceCorpusLoadError, match="未经审核"):
        _load_small_corpus(tmp_path)


def test_rejects_duplicate_source_id(tmp_path: Path) -> None:
    payload = _write_small_corpus(tmp_path)
    changed = deepcopy(payload)
    changed["source_documents"][1]["source_id"] = "SYSU-001"
    _replace_manifest(tmp_path, changed)

    with pytest.raises(SourceCorpusLoadError, match="来源ID重复"):
        _load_small_corpus(tmp_path)


def test_rejects_path_outside_corpus(tmp_path: Path) -> None:
    payload = _write_small_corpus(tmp_path)
    changed = deepcopy(payload)
    changed["source_documents"][0]["input_path"] = "../outside.md"
    _replace_manifest(tmp_path, changed)

    with pytest.raises(SourceCorpusLoadError, match="越出语料目录"):
        _load_small_corpus(tmp_path)


def test_rejects_manifest_document_count_mismatch(tmp_path: Path) -> None:
    payload = _write_small_corpus(tmp_path)
    changed = deepcopy(payload)
    changed["original_source_count"] = 1
    _replace_manifest(tmp_path, changed)

    with pytest.raises(SourceCorpusLoadError, match="声明的来源数量"):
        _load_small_corpus(tmp_path)
