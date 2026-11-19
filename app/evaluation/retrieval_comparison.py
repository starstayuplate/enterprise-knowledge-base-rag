"""Pure summary helpers for development-set retrieval comparisons."""

from __future__ import annotations

import math
import statistics


def validate_experiment_config(
    *,
    candidate_k: int,
    top_k: int,
    chunk_size: int,
    chunk_overlap: int,
) -> None:
    """Reject comparison settings that would make the experiment invalid."""
    if candidate_k <= 0 or top_k <= 0 or top_k > candidate_k:
        raise ValueError("必须满足candidate_k >= top_k > 0")
    if chunk_size <= 0 or chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("必须满足chunk_size > chunk_overlap >= 0")


def latency_summary(seconds: list[float]) -> dict:
    """Summarize one measured query pass without pretending it is a load test."""
    if not seconds:
        raise ValueError("耗时列表不能为空")
    ordered = sorted(seconds)
    p95_index = max(0, math.ceil(0.95 * len(ordered)) - 1)
    return {
        "sample_count": len(ordered),
        "total_seconds": sum(ordered),
        "mean_milliseconds": statistics.mean(ordered) * 1000,
        "median_milliseconds": statistics.median(ordered) * 1000,
        "p95_milliseconds_nearest_rank": ordered[p95_index] * 1000,
        "max_milliseconds": ordered[-1] * 1000,
    }


def summarize_method(records: list[dict], *, top_k: int) -> dict:
    """Aggregate source and required-evidence metrics for one method."""
    if not records:
        raise ValueError("方法记录不能为空")
    return {
        f"mean_source_group_coverage_at_{top_k}": statistics.mean(
            record["coverage"]["source_group_coverage_at_k"] for record in records
        ),
        f"mean_required_evidence_coverage_at_{top_k}": statistics.mean(
            record["coverage"]["required_evidence_coverage_at_k"]
            for record in records
        ),
        "all_required_evidence_found_count": sum(
            record["coverage"]["all_required_evidence_found"] for record in records
        ),
        "all_required_evidence_found_rate": statistics.mean(
            float(record["coverage"]["all_required_evidence_found"])
            for record in records
        ),
        f"first_required_source_mrr_at_{top_k}": statistics.mean(
            record["source_reciprocal_rank"] for record in records
        ),
        "query_latency": latency_summary(
            [record["query_seconds"] for record in records]
        ),
    }


def compare_to_dense(dense_records: list[dict], candidate_records: list[dict]) -> dict:
    """Report per-question evidence changes relative to the Dense baseline."""
    dense_by_id = {record["question_id"]: record for record in dense_records}
    candidate_by_id = {record["question_id"]: record for record in candidate_records}
    if len(dense_by_id) != len(dense_records) or len(candidate_by_id) != len(candidate_records):
        raise ValueError("方法记录中question_id不能重复")
    if set(dense_by_id) != set(candidate_by_id):
        raise ValueError("待比较方法的题目集合不一致")

    improved: list[str] = []
    worsened: list[str] = []
    unchanged: list[str] = []
    gained_all: list[str] = []
    lost_all: list[str] = []
    for question_id in dense_by_id:
        before = dense_by_id[question_id]["coverage"]
        after = candidate_by_id[question_id]["coverage"]
        before_value = before["required_evidence_coverage_at_k"]
        after_value = after["required_evidence_coverage_at_k"]
        if after_value > before_value:
            improved.append(question_id)
        elif after_value < before_value:
            worsened.append(question_id)
        else:
            unchanged.append(question_id)
        if not before["all_required_evidence_found"] and after["all_required_evidence_found"]:
            gained_all.append(question_id)
        if before["all_required_evidence_found"] and not after["all_required_evidence_found"]:
            lost_all.append(question_id)

    return {
        "required_evidence_coverage_improved_count": len(improved),
        "required_evidence_coverage_worsened_count": len(worsened),
        "required_evidence_coverage_unchanged_count": len(unchanged),
        "improved_question_ids": improved,
        "worsened_question_ids": worsened,
        "gained_all_required_evidence_question_ids": gained_all,
        "lost_all_required_evidence_question_ids": lost_all,
    }
