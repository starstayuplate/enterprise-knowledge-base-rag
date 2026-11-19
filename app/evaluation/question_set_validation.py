"""Structural validation helpers for frozen RAG evaluation question sets.

These checks deliberately do not run retrieval or generation.  They only
verify dataset shape and that annotated evidence locations still point to the
frozen corpus.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from app.evaluation.question_review import is_verified


EXPECTED_SCHEMA_VERSION = "v3-rag-question-candidate-2"
VALID_BUSINESS_STATUSES = {"answered", "refused", "conflict"}


def sha256_file(path: Path) -> str:
    """Return the lowercase SHA-256 digest of a file's exact bytes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_question_mode(question: dict) -> list[str]:
    """Validate fields that depend on the expected answer behavior."""
    question_id = question.get("question_id", "")
    status = question.get("expected_business_status")
    needs_clarification = question.get("needs_clarification")
    groups = question.get("required_evidence_groups")
    issues: list[str] = []

    if status not in VALID_BUSINESS_STATUSES:
        issues.append(f"{question_id}：expected_business_status无效")
    if not isinstance(needs_clarification, bool):
        issues.append(f"{question_id}：needs_clarification必须是布尔值")
    if not isinstance(groups, list):
        issues.append(f"{question_id}：required_evidence_groups必须是列表")
    elif status == "answered" and not groups:
        issues.append(f"{question_id}：answered题缺少必需证据组")
    if needs_clarification is True:
        if status != "refused":
            issues.append(f"{question_id}：需要澄清的题在现有RAG契约下应标refused")
        if not question.get("clarification_required_fields"):
            issues.append(f"{question_id}：缺少待澄清条件")
    if status == "refused" and not question.get("refusal_reason_code"):
        issues.append(f"{question_id}：refused题缺少拒答原因代码")
    return issues


def validate_question_dataset(
    dataset: dict,
    *,
    expected_split: str,
    expected_count: int,
    corpus_version: str,
    source_blocks_sha256: str,
    source_blocks: dict[str, list[dict]],
) -> dict:
    """Validate one question set without executing retrieval or generation."""
    issues: list[str] = []
    questions = dataset.get("questions", [])

    if dataset.get("corpus_version") != corpus_version:
        issues.append("题集语料版本与清单不一致")
    if dataset.get("schema_version") != EXPECTED_SCHEMA_VERSION:
        issues.append("题集核验标记模式不是统一布尔版")
    if dataset.get("source_blocks_sha256") != source_blocks_sha256:
        issues.append("题集来源块SHA-256与当前文件不一致")
    if not isinstance(questions, list):
        issues.append("题目列表格式不对")
        questions = []
    if len(questions) != expected_count:
        issues.append(f"题目数量应为{expected_count}，实际为{len(questions)}")

    block_index = {
        (source_id, block["block_id"]): block
        for source_id, blocks in source_blocks.items()
        for block in blocks
    }
    seen_question_ids: set[str] = set()
    verified_count = 0
    pending_question_ids: list[str] = []

    for question in questions:
        question_id = question.get("question_id", "")
        if not question_id or question_id in seen_question_ids:
            issues.append(f"题目ID为空或重复：{question_id!r}")
        seen_question_ids.add(question_id)
        if question.get("split") != expected_split:
            issues.append(f"{question_id}：split应为{expected_split}")
        for field in ("category", "near_duplicate_group", "question", "annotation_note"):
            if not question.get(field):
                issues.append(f"{question_id}：{field}不能为空")
        if not isinstance(question.get("history"), list):
            issues.append(f"{question_id}：history必须是列表")
        if not question.get("key_facts"):
            issues.append(f"{question_id}：key_facts不能为空")
        issues.extend(validate_question_mode(question))

        referenced_keys: set[tuple[str, str]] = set()
        references = question.get("source_references", [])
        if not isinstance(references, list):
            issues.append(f"{question_id}：source_references必须是列表")
            references = []
        for reference in references:
            key = (reference.get("source_id"), reference.get("block_id"))
            referenced_keys.add(key)
            block = block_index.get(key)
            if block is None:
                issues.append(f"{question_id}：来源位置不存在：{key}")
                continue
            if reference.get("page_number") != block.get("page_number"):
                issues.append(f"{question_id}：页码不一致：{key}")
            anchor = reference.get("anchor", "")
            if not anchor or anchor not in block["text"]:
                issues.append(f"{question_id}：文字锚点不在来源块内：{key}")

        groups = question.get("required_evidence_groups", [])
        if not isinstance(groups, list):
            groups = []
        for group_number, group in enumerate(groups, start=1):
            alternatives = group.get("any_of", [])
            if not group.get("purpose") or not alternatives:
                issues.append(f"{question_id}：第{group_number}组缺少用途或候选来源")
            for location in alternatives:
                key = (location.get("source_id"), location.get("block_id"))
                block = block_index.get(key)
                if block is None:
                    issues.append(f"{question_id}：必需证据位置不存在：{key}")
                    continue
                if location.get("page_number") != block.get("page_number"):
                    issues.append(f"{question_id}：必需证据页码不一致：{key}")
                if key not in referenced_keys:
                    issues.append(f"{question_id}：必需证据未列入source_references：{key}")

        try:
            verified = is_verified(question)
        except ValueError as error:
            issues.append(f"{question_id}：{error}")
        else:
            if verified:
                verified_count += 1
            else:
                pending_question_ids.append(question_id)

    return {
        "dataset_version": dataset.get("dataset_version"),
        "corpus_version": dataset.get("corpus_version"),
        "split": expected_split,
        "question_count": len(questions),
        "verified_question_count": verified_count,
        "pending_question_ids": pending_question_ids,
        "structural_issue_count": len(issues),
        "issues": issues,
        "business_answer_human_review": "not_checked_by_this_script",
        "retrieval_evaluation": "not_executed",
        "answer_quality_evaluation": "not_executed",
        "paid_model_calls": 0,
    }
