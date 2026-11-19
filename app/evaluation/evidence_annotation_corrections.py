"""Versioned corrections for confirmed equivalent evidence locations."""

from __future__ import annotations

from copy import deepcopy


def apply_evidence_annotation_corrections(
    questions: list[dict],
    corrections: list[dict],
) -> list[dict]:
    """Return a corrected copy; never mutate the frozen input questions."""
    corrected = deepcopy(questions)
    by_id = {question["question_id"]: question for question in corrected}
    if len(by_id) != len(corrected):
        raise ValueError("题目ID不能重复")

    for correction in corrections:
        question_id = correction["question_id"]
        purpose = correction["group_purpose"]
        location = correction["add_location"]
        question = by_id.get(question_id)
        if question is None:
            raise ValueError(f"修正引用了不存在的题目：{question_id}")
        matches = [
            group
            for group in question["required_evidence_groups"]
            if group["purpose"] == purpose
        ]
        if len(matches) != 1:
            raise ValueError(f"修正的证据组不存在或不唯一：{question_id}/{purpose}")
        any_of = matches[0]["any_of"]
        key = (location["source_id"], location["block_id"])
        existing = {(item["source_id"], item["block_id"]) for item in any_of}
        if key in existing:
            raise ValueError("修正位置已存在，不能重复添加")
        any_of.append(deepcopy(location))
    return corrected
