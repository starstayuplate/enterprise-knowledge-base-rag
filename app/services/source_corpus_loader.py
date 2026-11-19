"""Load a frozen source corpus into the read-only metadata contract."""

from __future__ import annotations

from datetime import date, datetime, timedelta
from hashlib import sha256
import json
from pathlib import Path
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.models.policy_metadata import DocumentMetadataRecord, PolicyStatus


DEFAULT_CORPUS_VERSION = "travel-policy-corpus"
DEFAULT_DOCUMENT_COUNT = 32

SOURCE_STATUS_MAP: dict[str, PolicyStatus] = {
    "historical_2022_not_current": "historical",
    "historical_guidance_before_2025_change": "historical",
    "public_as_fetched": "validity_unknown",
    "public_guidance_as_fetched_effective_date_unknown": (
        "validity_unknown"
    ),
    "special_scope_verify_applicability": "validity_unknown",
}


class SourceCorpusLoadError(ValueError):
    """The frozen source corpus failed a provenance or integrity check."""


class _ManifestDocument(BaseModel):
    model_config = ConfigDict(extra="ignore")

    source_id: str = Field(pattern=r"^SYSU-[0-9]{3}$")
    title: str = Field(min_length=1)
    url: str = Field(min_length=1, pattern=r"^https?://")
    policy_status: str = Field(min_length=1)
    input_path: str = Field(min_length=1)
    input_sha256: str = Field(
        min_length=64,
        max_length=64,
        pattern=r"^[0-9a-f]{64}$",
    )
    effective_date: date | None = None


class _SourceCorpusManifest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    corpus_version: str = Field(min_length=1)
    collected_at_utc: datetime
    original_source_count: int = Field(gt=0)
    source_documents: tuple[_ManifestDocument, ...]


def _load_manifest(path: Path) -> _SourceCorpusManifest:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        manifest = _SourceCorpusManifest.model_validate(payload)
    except (OSError, json.JSONDecodeError, ValidationError) as error:
        raise SourceCorpusLoadError("语料manifest无效") from error

    if manifest.collected_at_utc.utcoffset() != timedelta(0):
        raise SourceCorpusLoadError("collected_at_utc必须包含UTC时区")
    return manifest


def _resolve_input_path(corpus_root: Path, relative_value: str) -> Path:
    relative_path = Path(relative_value)
    if relative_path.is_absolute():
        raise SourceCorpusLoadError("input_path必须是语料目录内的相对路径")

    resolved_root = corpus_root.resolve()
    resolved_path = (resolved_root / relative_path).resolve()
    try:
        resolved_path.relative_to(resolved_root)
    except ValueError as error:
        raise SourceCorpusLoadError("input_path越出语料目录") from error

    if not resolved_path.is_file():
        raise SourceCorpusLoadError("语料输入文件不存在")
    return resolved_path


def _map_status(source_status: str) -> PolicyStatus:
    try:
        return SOURCE_STATUS_MAP[source_status]
    except KeyError as error:
        raise SourceCorpusLoadError("存在未经审核的来源状态") from error


def load_source_corpus_metadata(
    corpus_dir: Path,
    *,
    expected_corpus_version: str = DEFAULT_CORPUS_VERSION,
    expected_document_count: int = DEFAULT_DOCUMENT_COUNT,
) -> list[DocumentMetadataRecord]:
    """Validate a frozen corpus and return provenance-aware metadata.

    This function does not build embeddings, mutate the upload knowledge base,
    or call an external service.
    """

    if expected_document_count <= 0:
        raise ValueError("expected_document_count必须大于0")

    manifest = _load_manifest(corpus_dir / "manifest.json")
    if manifest.corpus_version != expected_corpus_version:
        raise SourceCorpusLoadError("语料版本不匹配")
    if manifest.original_source_count != expected_document_count:
        raise SourceCorpusLoadError("manifest声明的来源数量不匹配")
    if len(manifest.source_documents) != expected_document_count:
        raise SourceCorpusLoadError("manifest实际来源数量不匹配")

    source_ids = [item.source_id for item in manifest.source_documents]
    if len(set(source_ids)) != len(source_ids):
        raise SourceCorpusLoadError("来源ID重复")

    expected_source_ids = {
        f"SYSU-{number:03d}"
        for number in range(1, expected_document_count + 1)
    }
    if set(source_ids) != expected_source_ids:
        raise SourceCorpusLoadError("来源ID集合不完整")

    records: list[DocumentMetadataRecord] = []
    for item in manifest.source_documents:
        input_path = _resolve_input_path(corpus_dir, item.input_path)
        content = input_path.read_bytes()
        if not content:
            raise SourceCorpusLoadError("语料输入文件不能为空")
        if sha256(content).hexdigest() != item.input_sha256:
            raise SourceCorpusLoadError("语料输入文件哈希不匹配")

        status = _map_status(item.policy_status)
        records.append(
            DocumentMetadataRecord(
                document_id=item.source_id,
                source_filename=input_path.name,
                stored_filename=input_path.name,
                content_hash=item.input_sha256,
                size_bytes=len(content),
                version=manifest.corpus_version,
                status=status,
                effective_date=item.effective_date,
                metadata_source="corpus_manifest",
                source_title=item.title,
                source_url=item.url,
                snapshot_at_utc=manifest.collected_at_utc,
            )
        )

    return records
