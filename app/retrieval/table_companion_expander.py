"""Add narrowly matched comparison rows from the same structured table."""

from __future__ import annotations

import re

from app.models.chunk import ChunkRecord
from app.models.retrieval import SearchResult

FIELD_PATTERN = re.compile(r"(?:^|[\n|])\s*([^|：\n]+)：([^|\n]+)")
IDENTITY_FIELDS = ("人员岗位职级", "城市")


def _funding_key(text: str) -> str | None:
    if "其他经费" in text:
        return "other"
    if "竞争性科研经费" in text and "非竞争性科研经费" not in text:
        return "competitive"
    return None


def _requested_funding_keys(question: str) -> set[str]:
    keys = set()
    if "竞争性科研经费" in question and "非竞争性科研经费" not in question:
        keys.add("competitive")
    if "其他经费" in question:
        keys.add("other")
    return keys


def _fields(chunk: ChunkRecord) -> dict[str, str]:
    fields: dict[str, str] = {}
    for key, value in FIELD_PATTERN.findall(chunk.text):
        fields[key.strip()] = value.strip()
    return fields


def _same_identity(left: dict[str, str], right: dict[str, str]) -> bool:
    shared = [field for field in IDENTITY_FIELDS if field in left and field in right]
    return bool(shared) and all(left[field] == right[field] for field in shared)


def add_requested_table_companions(
    *,
    question: str,
    anchors: list[SearchResult],
    all_chunks: list[ChunkRecord],
    max_companions_per_anchor: int = 2,
    max_total_companions: int = 10,
) -> list[SearchResult]:
    """Complete explicitly requested funding comparisons without using gold labels.

    A companion must be in the same source and heading path, share the personnel
    or city identity, and represent another funding category named in the query.
    """
    if max_companions_per_anchor < 0 or max_total_companions < 0:
        raise ValueError("表格配对行上限不能为负数")
    requested = _requested_funding_keys(question)
    if len(requested) < 2 or not anchors or max_total_companions == 0:
        return list(anchors)

    chunks_by_document: dict[str, list[ChunkRecord]] = {}
    for chunk in all_chunks:
        chunks_by_document.setdefault(chunk.document_id, []).append(chunk)
    for chunks in chunks_by_document.values():
        chunks.sort(key=lambda item: item.chunk_index)

    selected = list(anchors)
    seen = {result.chunk.chunk_id for result in selected}
    companion_count = 0
    for anchor in anchors:
        anchor_fields = _fields(anchor.chunk)
        anchor_category = _funding_key(anchor_fields.get("分类", ""))
        if anchor_category not in requested:
            continue
        added_for_anchor = 0
        for candidate in chunks_by_document.get(anchor.chunk.document_id, []):
            if candidate.chunk_id in seen or candidate.heading_path != anchor.chunk.heading_path:
                continue
            candidate_fields = _fields(candidate)
            candidate_category = _funding_key(candidate_fields.get("分类", ""))
            if (
                candidate_category not in requested
                or candidate_category == anchor_category
                or not _same_identity(anchor_fields, candidate_fields)
            ):
                continue
            seen.add(candidate.chunk_id)
            selected.append(
                SearchResult(
                    rank=len(selected) + 1,
                    score=anchor.score,
                    chunk=candidate,
                )
            )
            added_for_anchor += 1
            companion_count += 1
            if (
                added_for_anchor == max_companions_per_anchor
                or companion_count == max_total_companions
            ):
                break
        if companion_count == max_total_companions:
            break
    return selected
