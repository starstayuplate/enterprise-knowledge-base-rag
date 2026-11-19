import pytest

from app.models.generation import (
    Citation,
    GenerationResult,
)
from app.models.source_retrieval import SourceRetrievalResponse
from app.ui.presentation import (
    build_assistant_message,
    format_page_label,
    format_status_label,
    format_snippet,
)


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        ("answered", "已根据知识库回答"),
        ("refused", "知识库依据不足"),
        ("conflict", "发现制度冲突"),
        ("evidence_retrieved", "已检索来源，尚未生成结论"),
        ("no_evidence", "未检索到来源"),
        ("unexpected", "未知状态"),
    ],
)
def test_format_status_label(
    status: str,
    expected: str,
) -> None:
    assert format_status_label(status) == expected


@pytest.mark.parametrize(
    ("page_number", "expected"),
    [
        (3, "第 3 页"),
        (None, "无页码"),
    ],
)
def test_format_page_label(
    page_number: int | None,
    expected: str,
) -> None:
    assert format_page_label(page_number) == expected


def test_build_answered_message_keeps_citation() -> None:
    citation = Citation(
        evidence_rank=1,
        source_filename="policy.md",
        page_number=None,
        chunk_id="doc-test-chunk-000",
        snippet="员工每年享受5天年假。",
    )
    result = GenerationResult(
        status="answered",
        answer="员工每年享受5天年假。[证据 1]",
        citations=[citation],
        detail=None,
    )

    message = build_assistant_message(result)

    assert message["role"] == "assistant"
    assert message["status"] == "answered"
    assert message["content"] == result.answer
    assert message["citations"] == [
        citation.model_dump()
    ]


def test_build_refused_message_uses_detail() -> None:
    result = GenerationResult(
        status="refused",
        answer=None,
        citations=[],
        detail="知识库中没有可靠依据。",
    )

    message = build_assistant_message(result)

    assert message["content"] == result.detail
    assert message["citations"] == []


def test_build_source_evidence_message_marks_generation_as_not_performed(
) -> None:
    result = SourceRetrievalResponse.model_validate(
        {
            "status": "evidence_retrieved",
            "question": "武汉住宿标准是多少？",
            "generation_performed": False,
            "retrieval_mode": "controlled_hybrid",
            "evidence": [
                {
                    "rank": 1,
                    "score": 0.91,
                    "document_id": "SYSU-006",
                    "source_filename": "SYSU-006.html",
                    "source_title": "住宿费标准表",
                    "source_url": "https://example.com/policy",
                    "policy_status": "validity_unknown",
                    "snapshot_at_utc": "2026-10-01T00:00:00Z",
                    "page_number": None,
                    "chunk_id": "source-chunk-001",
                    "source_block_ids": ["B001"],
                    "heading_path": ["住宿费标准表"],
                    "snippet": "武汉住宿费限额为350元。",
                }
            ],
            "trace": {
                "allowed_document_ids": ["SYSU-006"],
                "subqueries": [],
                "anchor_chunk_ids": ["source-chunk-001"],
                "table_companion_chunk_ids": [],
                "enumerated_companion_chunk_ids": [],
                "context_pack_chunk_ids": ["source-chunk-001"],
            },
        }
    )

    message = build_assistant_message(result)

    assert message["status"] == "evidence_retrieved"
    assert message["generation_performed"] is False
    assert "尚未生成或确认制度结论" in message["content"]
    assert message["evidence"][0]["document_id"] == "SYSU-006"
    assert message["trace"]["allowed_document_ids"] == ["SYSU-006"]


def test_build_no_evidence_message_is_not_presented_as_answer() -> None:
    result = SourceRetrievalResponse.model_validate(
        {
            "status": "no_evidence",
            "question": "未知制度是什么？",
            "evidence": [],
            "trace": {
                "allowed_document_ids": [],
                "subqueries": [],
                "anchor_chunk_ids": [],
                "table_companion_chunk_ids": [],
                "enumerated_companion_chunk_ids": [],
                "context_pack_chunk_ids": [],
            },
        }
    )

    message = build_assistant_message(result)

    assert message["status"] == "no_evidence"
    assert message["generation_performed"] is False
    assert message["evidence"] == []
    assert "未生成制度结论" in message["content"]


def test_format_snippet_removes_front_matter() -> None:
    snippet = (
        "---\n"
        "document_id: DOC-002\n"
        "status: active\n"
        "---\n\n"
        "# 请假管理制度\n\n"
        "员工每年享受5天年假。"
    )

    assert format_snippet(snippet) == (
        "# 请假管理制度\n\n"
        "员工每年享受5天年假。"
    )


def test_format_snippet_keeps_plain_text() -> None:
    snippet = "员工每年享受5天年假。"

    assert format_snippet(snippet) == snippet


def test_format_snippet_selects_question_relevant_markdown_section() -> None:
    snippet = """# 请假管理制度

## 第一章 适用范围

本制度适用于全体员工。

## 第二章 年假

员工连续工作满1年后，每个自然年度可享受5天年假。年假申请应在计划休假日前提交，并获得直属负责人批准。

## 第三章 病假

连续请病假2天及以上，应提供医疗机构出具的证明。
"""

    assert format_snippet(
        snippet,
        relevance_text="年假有几天？员工每年可以享受5天年假。",
    ) == (
        "## 第二章 年假\n\n"
        "员工连续工作满1年后，每个自然年度可享受5天年假。"
        "年假申请应在计划休假日前提交，并获得直属负责人批准。"
    )
