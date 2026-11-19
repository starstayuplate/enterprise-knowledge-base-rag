"""Build a reproducible freeze manifest for development and sealed test sets."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path


def _canonical_sha256(values: list[str]) -> str:
    payload = json.dumps(sorted(values), ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _normalize_question(text: str) -> str:
    """Normalize punctuation and whitespace for exact cross-split comparison."""
    return re.sub(r"[\W_]+", "", text, flags=re.UNICODE).lower()


def _summarize(dataset: dict, path: Path, *, file_sha256: str) -> dict:
    questions = dataset["questions"]
    return {
        "path": path.as_posix(),
        "dataset_version": dataset.get("dataset_version"),
        "question_count": len(questions),
        "file_sha256": file_sha256,
        "question_ids_sha256": _canonical_sha256(
            [question["question_id"] for question in questions]
        ),
        "near_duplicate_groups_sha256": _canonical_sha256(
            [question["near_duplicate_group"] for question in questions]
        ),
        "category_counts": dict(sorted(Counter(
            question["category"] for question in questions
        ).items())),
    }


def build_freeze_manifest(
    development: dict,
    sealed_test: dict,
    *,
    development_path: Path,
    sealed_test_path: Path,
    development_sha256: str,
    sealed_test_sha256: str,
) -> dict:
    """Validate split isolation and return the immutable manifest payload."""
    dev_questions = development["questions"]
    test_questions = sealed_test["questions"]
    if len(dev_questions) != 80 or len(test_questions) != 40:
        raise ValueError("冻结题集必须恰好包含80道开发题和40道测试题")
    if development.get("corpus_version") != sealed_test.get("corpus_version"):
        raise ValueError("开发集和测试集的语料版本不一致")
    if development.get("source_blocks_sha256") != sealed_test.get("source_blocks_sha256"):
        raise ValueError("开发集和测试集的来源块哈希不一致")
    if any(question.get("split") != "development" for question in dev_questions):
        raise ValueError("开发集包含非development题目")
    if any(question.get("split") != "test" for question in test_questions):
        raise ValueError("测试集包含非test题目")

    dev_ids = [question["question_id"] for question in dev_questions]
    test_ids = [question["question_id"] for question in test_questions]
    if len(set(dev_ids)) != len(dev_ids) or len(set(test_ids)) != len(test_ids):
        raise ValueError("同一题集内存在重复question_id")
    id_overlap = sorted(set(dev_ids) & set(test_ids))
    if id_overlap:
        raise ValueError(f"开发集与测试集question_id交叉：{id_overlap}")

    dev_groups = {question["near_duplicate_group"] for question in dev_questions}
    test_groups = {question["near_duplicate_group"] for question in test_questions}
    group_overlap = sorted(dev_groups & test_groups)
    if group_overlap:
        raise ValueError(f"近重复题组跨越开发集与测试集：{group_overlap}")

    dev_text_index = {
        _normalize_question(question["question"]): question["question_id"]
        for question in dev_questions
    }
    normalized_text_overlap = sorted(
        (dev_text_index[normalized], question["question_id"])
        for question in test_questions
        if (normalized := _normalize_question(question["question"])) in dev_text_index
    )
    if normalized_text_overlap:
        raise ValueError(f"规范化题干跨开发集与测试集重复：{normalized_text_overlap}")

    return {
        "schema_version": "v3-question-set-freeze-manifest-1",
        "status": "frozen",
        "corpus_version": development.get("corpus_version"),
        "source_blocks_sha256": development.get("source_blocks_sha256"),
        "development": _summarize(
            development, development_path, file_sha256=development_sha256
        ),
        "sealed_test": _summarize(
            sealed_test, sealed_test_path, file_sha256=sealed_test_sha256
        ),
        "isolation_checks": {
            "question_id_overlap_count": 0,
            "near_duplicate_group_overlap_count": 0,
            "normalized_question_overlap_count": 0,
        },
        "sealed_test_policy": {
            "allowed_before_scored": [
                "schema_validation",
                "source_locator_validation",
                "hash_verification",
                "split_leakage_check",
            ],
            "forbidden_before_scored": [
                "retrieval_scoring",
                "generation",
                "parameter_selection",
                "error_driven_tuning",
            ],
            "first_scored_use": "Scored",
        },
        "sealed_test_retrieval_evaluation": "not_executed",
        "sealed_test_answer_quality_evaluation": "not_executed",
        "paid_model_calls": 0,
    }


def verify_freeze_manifest(manifest: dict, *, root: Path) -> list[str]:
    """Rebuild the deterministic manifest and report any frozen-file drift."""
    issues: list[str] = []
    development_info = manifest.get("development", {})
    test_info = manifest.get("sealed_test", {})
    development_path = root / development_info.get("path", "")
    test_path = root / test_info.get("path", "")
    if not development_path.is_file():
        issues.append("冻结开发集文件不存在")
    if not test_path.is_file():
        issues.append("封存测试集文件不存在")
    if issues:
        return issues

    development_sha256 = hashlib.sha256(development_path.read_bytes()).hexdigest()
    test_sha256 = hashlib.sha256(test_path.read_bytes()).hexdigest()
    if development_sha256 != development_info.get("file_sha256"):
        issues.append("冻结开发集文件SHA-256发生变化")
    if test_sha256 != test_info.get("file_sha256"):
        issues.append("封存测试集文件SHA-256发生变化")
    if issues:
        return issues

    development = json.loads(development_path.read_text(encoding="utf-8"))
    sealed_test = json.loads(test_path.read_text(encoding="utf-8"))
    try:
        rebuilt = build_freeze_manifest(
            development,
            sealed_test,
            development_path=Path(development_info["path"]),
            sealed_test_path=Path(test_info["path"]),
            development_sha256=development_sha256,
            sealed_test_sha256=test_sha256,
        )
    except (KeyError, ValueError) as error:
        issues.append(str(error))
        return issues
    if rebuilt != manifest:
        issues.append("冻结清单内容与当前题集重建结果不一致")
    return issues
