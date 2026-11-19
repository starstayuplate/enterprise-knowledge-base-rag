import pytest

from app.evaluation.evidence_annotation_corrections import (
    apply_evidence_annotation_corrections,
)


def _questions() -> list[dict]:
    return [
        {
            "question_id": "Q1",
            "required_evidence_groups": [
                {
                    "purpose": "据实报销",
                    "any_of": [{"source_id": "A", "block_id": "B1"}],
                }
            ],
        }
    ]


def test_adds_equivalent_location_without_mutating_frozen_input() -> None:
    original = _questions()
    corrected = apply_evidence_annotation_corrections(
        original,
        [
            {
                "question_id": "Q1",
                "group_purpose": "据实报销",
                "add_location": {"source_id": "C", "block_id": "B2"},
            }
        ],
    )

    assert original[0]["required_evidence_groups"][0]["any_of"] == [
        {"source_id": "A", "block_id": "B1"}
    ]
    assert corrected[0]["required_evidence_groups"][0]["any_of"][-1] == {
        "source_id": "C",
        "block_id": "B2",
    }


def test_rejects_unknown_group_or_duplicate_location() -> None:
    with pytest.raises(ValueError, match="不存在或不唯一"):
        apply_evidence_annotation_corrections(
            _questions(),
            [
                {
                    "question_id": "Q1",
                    "group_purpose": "不存在",
                    "add_location": {"source_id": "C", "block_id": "B2"},
                }
            ],
        )
    with pytest.raises(ValueError, match="已存在"):
        apply_evidence_annotation_corrections(
            _questions(),
            [
                {
                    "question_id": "Q1",
                    "group_purpose": "据实报销",
                    "add_location": {"source_id": "A", "block_id": "B1"},
                }
            ],
        )
