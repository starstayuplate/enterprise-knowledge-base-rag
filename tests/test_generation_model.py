import pytest
from pydantic import ValidationError

from app.models.generation import (
    Citation,
    GenerationResult,
    ModelGenerationPayload,
)


def test_answered_accepts_answer_with_citation() -> None:
    citation = Citation(
        evidence_rank=1,
        source_filename="DOC-002_请假管理制度.md",
        page_number=None,
        chunk_id="DOC-002-chunk-000",
        snippet="员工每年可以享受5天年假。",
    )
    result = GenerationResult(
        status="answered",
        answer="年假为5天。",
        citations=[citation],
        detail=None,
    )
    assert result.status == "answered"
    assert result.answer == "年假为5天。"
    assert result.citations == [citation]
    assert result.detail is None


def test_answered_rejects_missing_citations() -> None:
    with pytest.raises(ValidationError):
        GenerationResult(
            status="answered",
            answer="年假为5天。",
            citations=[],
            detail=None,
        )


def test_refused_accepts_empty_answer_and_citations() -> None:
    result = GenerationResult(
        status="refused",
        answer=None,
        citations=[],
        detail="根据现有资料无法回答该问题。",
    )

    assert result.status == "refused"
    assert result.answer is None
    assert result.citations == []
    assert result.detail == "根据现有资料无法回答该问题。"


def test_refused_rejects_claimed_answer() -> None:
    with pytest.raises(ValidationError):
        GenerationResult(
            status="refused",
            answer="公司提供500元停车补贴。",
            citations=[],
            detail="根据现有资料无法回答该问题。",
        )


def test_refused_allows_explanatory_citations() -> None:
    citation = Citation(
        evidence_rank=1,
        source_filename="DOC-003_加班与调休管理制度.md",
        page_number=None,
        chunk_id="DOC-003-chunk-000",
        snippet="员工每年可以享受5天年假。",
    )

    result = GenerationResult(
        status="refused",
        answer=None,
        citations=[citation],
        detail="现有制度没有现金加班费倍数规则。",
    )

    assert result.status == "refused"
    assert result.answer is None
    assert result.citations == [citation]


def test_model_payload_accepts_refusal_with_citation_ranks() -> None:
    payload = ModelGenerationPayload(
        status="refused",
        answer=None,
        detail="现有制度没有现金加班费倍数规则。",
        citation_ranks=[3],
    )

    assert payload.status == "refused"
    assert payload.citation_ranks == [3]


def test_model_payload_rejects_answered_detail() -> None:
    with pytest.raises(ValidationError, match="answered的detail必须为空"):
        ModelGenerationPayload(
            status="answered",
            answer="员工个人原因旅行不适用该制度。[证据 1]",
            detail="这不代表公司没有其他规定。",
            citation_ranks=[1],
        )


def test_conflict_accepts_detail_with_two_citations() -> None:
    citation1 = Citation(
        evidence_rank=1,
        source_filename="DOC-011_加班餐费补贴规定.md",
        page_number=None,
        chunk_id="DOC-011-chunk-000",
        snippet="员工每年可以享受5天年假。",
    )
    citation2 = Citation(
        evidence_rank=2,
        source_filename="DOC-012_费用报销补充规定.md",
        page_number=None,
        chunk_id="DOC-012-chunk-000",
        snippet="员工每年可以享受5天年假。",
    )

    result = GenerationResult(
        status="conflict",
        answer=None,
        citations=[citation1, citation2],
        detail="两份有效制度对报销上限规定不一致。",
    )

    assert result.status == "conflict"
    assert result.answer is None
    assert result.citations == [citation1, citation2]


def test_model_payload_accepts_conflict_with_two_ranks() -> None:
    payload = ModelGenerationPayload(
        status="conflict",
        answer=None,
        detail="两份制度对报销上限规定不一致。",
        citation_ranks=[1, 2],
    )

    assert payload.status == "conflict"
    assert payload.citation_ranks == [1, 2]


def test_conflict_rejects_only_one_citation() -> None:
    citation = Citation(
        evidence_rank=1,
        source_filename="DOC-011_加班餐费补贴规定.md",
        page_number=None,
        chunk_id="DOC-011-chunk-000",
        snippet="员工每年可以享受5天年假。",
    )

    with pytest.raises(
        ValidationError,
        match="conflict必须包含至少两条冲突证据",
    ):
        GenerationResult(
            status="conflict",
            answer=None,
            citations=[citation],
            detail="存在冲突。",
        )


def test_model_payload_rejects_duplicate_citation_ranks() -> None:
    with pytest.raises(
        ValidationError,
        match="citation_ranks不能包含重复rank",
    ):
        ModelGenerationPayload(
            status="conflict",
            answer=None,
            detail="存在冲突。",
            citation_ranks=[1, 1],
        )


def test_generation_result_rejects_duplicate_evidence_ranks() -> None:
    citation = Citation(
        evidence_rank=1,
        source_filename="DOC-011_加班餐费补贴规定.md",
        page_number=None,
        chunk_id="DOC-011-chunk-000",
        snippet="员工每年可以享受5天年假。",
    )

    with pytest.raises(
        ValidationError,
        match="citations不能包含重复的evidence_rank",
    ):
        GenerationResult(
            status="conflict",
            answer=None,
            citations=[citation, citation.model_copy()],
            detail="存在冲突。",
        )
