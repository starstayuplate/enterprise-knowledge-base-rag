import asyncio
import pytest

from app.generation.generator import (
    REFUSAL_MESSAGE,
    SYSTEM_PROMPT,
    ModelOutputError,
    RAGGenerator,
    build_citations,
    build_mandatory_self_check,
    extract_citation_ranks,
    extract_model_evidence_ranks,
    guard_answered_completeness,
    guard_arithmetic_consistency,
    merge_model_evidence_ranks,
    parse_model_payload,
    render_text_with_citations,
)
from app.models.chunk import ChunkRecord
from app.models.retrieval import SearchResult


class FakeLLMClient:
    def __init__(
        self,
        response: str = (
            '{"status":"answered",'
            '"answer":"员工每年可以享受5天年假。[证据 1]",'
            '"detail":null,"citation_ranks":[1]}'
        ),
    ) -> None:
        self.call_count = 0
        self.received_messages: list[dict[str, str]] | None = None
        self.response = response

    async def generate(
        self,
        messages: list[dict[str, str]],
    ) -> str:
        self.call_count += 1
        self.received_messages = messages
        return self.response


def test_generator_builds_one_request_with_all_evidence() -> None:
    chunk1 = ChunkRecord(
        chunk_id="DOC-002-chunk-000",
        document_id="DOC-002",
        source_filename="DOC-002_请假管理制度.md",
        page_number=None,
        title="请假管理制度",
        text="员工连续工作满1年后，每年可以享受5天年假。",
        chunk_index=0,
        token_count=25,
    )

    result1 = SearchResult(
        rank=1,
        score=0.5833,
        chunk=chunk1,
    )

    chunk2 = ChunkRecord(
        chunk_id="DOC-001-chunk-001",
        document_id="DOC-001",
        source_filename="DOC-001_考勤管理制度.md",
        page_number=3,
        title="考勤管理制度",
        text="员工每个自然月最多可以申请补卡3次。",
        chunk_index=1,
        token_count=22,
    )

    result2 = SearchResult(
        rank=2,
        score=0.4424,
        chunk=chunk2,
    )
    client = FakeLLMClient()
    generator = RAGGenerator(client)

    generation_result = asyncio.run(
        generator.generate(
            question="员工有哪些相关规定？",
            results=[result1, result2],
        )
    )
    assert generation_result.status == "answered"
    assert generation_result.answer == "员工每年可以享受5天年假。[来源 1]"
    assert generation_result.detail is None
    assert len(generation_result.citations) == 1

    assert client.call_count == 1
    messages = client.received_messages
    assert messages is not None
    assert len(messages) == 2
    assert messages[0]["role"] == "system"
    assert messages[1]["role"] == "user"
    user_content = messages[1]["content"]
    assert result1.chunk.chunk_id in user_content
    assert result2.chunk.chunk_id in user_content
    assert "员工有哪些相关规定？" in user_content

    citation = generation_result.citations[0]
    assert citation.evidence_rank == 1
    assert citation.source_filename == "DOC-002_请假管理制度.md"
    assert citation.page_number is None
    assert citation.chunk_id == "DOC-002-chunk-000"
    assert citation.snippet == chunk1.text
    assert citation.document_id == chunk1.document_id


def test_extract_citation_ranks_deduplicates_in_order() -> None:
    answer = (
        "年假5天。[证据 1]"
        "补卡3次。[证据2]"
        "再次引用。[证据 1]"
    )

    assert extract_citation_ranks(answer) == [1, 2]


def test_extract_citation_ranks_returns_empty_when_missing() -> None:
    answer = "这段答案没有引用标记。"

    assert extract_citation_ranks(answer) == []


def test_collects_prose_evidence_ranks_and_merges_structured_citations() -> None:
    payload = parse_model_payload(
        '{"status":"refused","answer":null,'
        '"detail":"证据1、2、3为交通示例，证据6为票务规则。",'
        '"citation_ranks":[7]}'
    )

    assert extract_model_evidence_ranks(payload.detail) == [1, 2, 3, 6]
    assert merge_model_evidence_ranks(payload).citation_ranks == [1, 2, 3, 6, 7]


def test_build_citations_rejects_unknown_rank() -> None:
    with pytest.raises(
        ValueError,
        match="模型引用了不存在的证据：99",
    ):
        build_citations(
            citation_ranks=[99],
            results=[],
        )


def test_generator_returns_refused_for_structured_refusal() -> None:
    client = FakeLLMClient(
        response=(
            '{"status":"refused","answer":null,'
            f'"detail":"{REFUSAL_MESSAGE}资料未提及停车补贴。",'
            '"citation_ranks":[]}'
        )
    )
    generator = RAGGenerator(client)

    result = asyncio.run(
        generator.generate(
            question="公司每月提供多少元停车补贴？",
            results=[],
        )
    )

    assert result.status == "refused"
    assert result.answer is None
    assert result.citations == []
    assert result.detail.startswith(REFUSAL_MESSAGE)
    assert client.call_count == 1


def test_guard_converts_partial_answer_that_admits_missing_evidence_to_refusal() -> None:
    payload = parse_model_payload(
        '{"status":"answered",'
        '"answer":"竞争性经费为公务舱；现有证据未直接规定其他经费舱位。",'
        '"detail":null,"citation_ranks":[1]}'
    )

    guarded = guard_answered_completeness(payload)

    assert guarded.status == "refused"
    assert guarded.answer is None
    assert guarded.detail is not None
    assert guarded.detail.startswith(REFUSAL_MESSAGE)
    assert guarded.citation_ranks == [1]


def test_guard_keeps_complete_answer_unchanged() -> None:
    payload = parse_model_payload(
        '{"status":"answered","answer":"分别为公务舱和经济舱。",'
        '"detail":null,"citation_ranks":[1,2]}'
    )

    assert guard_answered_completeness(payload) == payload


def test_guard_keeps_supported_version_boundary_answer() -> None:
    payload = parse_model_payload(
        '{"status":"answered",'
        '"answer":"现有资料未说明两个版本的衔接关系，因此不能直接把旧时限当作当前要求。",'
        '"detail":null,"citation_ranks":[1,2]}'
    )

    assert guard_answered_completeness(payload) == payload


def test_guard_keeps_actual_version_boundary_answer_when_question_asks_it() -> None:
    payload = parse_model_payload(
        '{"status":"answered",'
        '"answer":"两项时限分别是45天和次年3月31日。现有证据未说明该FAQ与2022年办法的版本关系或效力先后，因此不能直接把45天当作当前要求。",'
        '"detail":null,"citation_ranks":[1,4]}'
    )

    guarded = guard_answered_completeness(
        payload,
        question="能否不核验版本就把2022年45天直接当作当前要求？",
    )

    assert guarded == payload


def test_guard_still_rejects_business_gap_in_a_version_related_question() -> None:
    payload = parse_model_payload(
        '{"status":"answered",'
        '"answer":"旧版本规定公务舱；现有证据未直接规定其他经费舱位。",'
        '"detail":null,"citation_ranks":[1]}'
    )

    guarded = guard_answered_completeness(
        payload,
        question="当前版本下两类经费分别可以乘坐什么舱位？",
    )

    assert guarded.status == "refused"


def test_system_prompt_preserves_explicit_question_conditions() -> None:
    assert "题干已经明确写出的总天数" in SYSTEM_PROMPT
    assert "普通白天动车" in SYSTEM_PROMPT
    assert "按“其他费用”核对" in SYSTEM_PROMPT
    assert "必须先选择与问题全部条件一致的行" in SYSTEM_PROMPT
    assert "300减120只能等于180" in SYSTEM_PROMPT
    assert "代入题干给出的具体数值后结论相同" in SYSTEM_PROMPT
    assert "比较题可以分别引用" in SYSTEM_PROMPT
    assert "8.8折对应乘以0.88" in SYSTEM_PROMPT
    assert "不得表述成“可以先发生再告知”" in SYSTEM_PROMPT
    assert "无异议后方可" in SYSTEM_PROMPT
    assert "目录命中不等于已取得全文" in SYSTEM_PROMPT
    assert "同时保留一般立场和例外条件" in SYSTEM_PROMPT


def test_mandatory_self_check_repeats_only_relevant_high_risk_rules() -> None:
    checklist = build_mandatory_self_check(
        question=(
            "一次租车24000元，另行凭票报销后，"
            "请逐字给出所问版本的条文。"
        ),
        context=(
            "原则上不提倡。达到5000元以上需要合同；"
            "达到20000元以上需要合同。专项规则规定另行凭票并核减包干额。"
        ),
    )

    assert "逐项核对" in checklist
    assert "分别代入证据中的每个门槛" in checklist
    assert "一般立场和例外条件" in checklist
    assert "不能把“不提倡”改写成“不得”或“禁止”" in checklist
    assert "不得再用一般二选一规则" in checklist
    assert "不表示文件不存在" in checklist
    assert "不能拿其他年份或版本冒充" in checklist


def test_mandatory_self_check_does_not_add_unrelated_special_rules() -> None:
    checklist = build_mandatory_self_check(
        question="员工每年有几天年假？",
        context="员工连续工作满一年后可以休年假。",
    )

    assert "逐项核对" in checklist
    assert "门槛" not in checklist
    assert "一般立场和例外条件" not in checklist
    assert "二选一规则" not in checklist
    assert "文件不存在" not in checklist


def test_arithmetic_guard_rejects_inconsistent_simple_equation() -> None:
    payload = parse_model_payload(
        '{"status":"answered","answer":"每天标准300元，扣除120元，因此300－120＝220元。",'
        '"detail":null,"citation_ranks":[1]}'
    )

    guarded = guard_arithmetic_consistency(payload)

    assert guarded.status == "refused"
    assert guarded.answer is None
    assert guarded.detail is not None
    assert "算式与结果不一致" in guarded.detail
    assert guarded.citation_ranks == [1]


def test_arithmetic_guard_keeps_consistent_simple_equation() -> None:
    payload = parse_model_payload(
        '{"status":"answered","answer":"每天标准300元，扣除120元，因此300－120＝180元。",'
        '"detail":null,"citation_ranks":[1]}'
    )

    assert guard_arithmetic_consistency(payload) == payload


def test_arithmetic_guard_rejects_discount_factor_mismatch() -> None:
    payload = parse_model_payload(
        '{"status":"answered","answer":"按8.8折（1200×0.8=960元）计算。",'
        '"detail":null,"citation_ranks":[1]}'
    )

    guarded = guard_arithmetic_consistency(payload)

    assert guarded.status == "refused"
    assert guarded.answer is None
    assert guarded.detail is not None
    assert "折扣与乘数不一致" in guarded.detail


def test_arithmetic_guard_keeps_matching_discount_factor() -> None:
    payload = parse_model_payload(
        '{"status":"answered","answer":"按8.8折（1200×0.88=1056元）计算。",'
        '"detail":null,"citation_ranks":[1]}'
    )

    assert guard_arithmetic_consistency(payload) == payload


def test_arithmetic_guard_does_not_misread_compound_equation() -> None:
    payload = parse_model_payload(
        '{"status":"answered","answer":"三天合计为100×3－40×3＝180元。",'
        '"detail":null,"citation_ranks":[1]}'
    )

    assert guard_arithmetic_consistency(payload) == payload

def test_generator_rejects_invalid_payload_without_citation() -> None:
    client = FakeLLMClient(
        response=(
            '{"status":"answered","answer":"公司每月提供500元停车补贴。",'
            '"detail":null,"citation_ranks":[]}'
        )
    )
    generator = RAGGenerator(client)

    with pytest.raises(
        ModelOutputError,
        match="模型生成结果无效",
    ):
        asyncio.run(
            generator.generate(
                question="公司每月提供多少元停车补贴？",
                results=[],
            )
        )


def test_generator_allows_refusal_with_explanation_and_citation() -> None:
    client = FakeLLMClient(
        response=(
            '{"status":"refused","answer":null,'
            f'"detail":"{REFUSAL_MESSAGE}加班制度没有现金加班费倍数规则。[证据 1]",'
            '"citation_ranks":[1]}'
        )
    )
    generator = RAGGenerator(client)

    result = asyncio.run(
        generator.generate(
            question="员工加班可以按照几倍工资获得现金加班费？",
            results=[
                SearchResult(
                    rank=1,
                    score=0.5,
                    chunk=ChunkRecord(
                        chunk_id="DOC-003-chunk-000",
                        document_id="DOC-003",
                        source_filename="DOC-003_加班与调休管理制度.md",
                        page_number=None,
                        title="加班与调休管理制度",
                        text="本制度说明加班与调休规则。",
                        chunk_index=0,
                        token_count=10,
                    ),
                )
            ],
        )
    )

    assert result.status == "refused"
    assert result.answer is None
    assert len(result.citations) == 1
    assert result.detail.startswith(REFUSAL_MESSAGE)


def test_parse_model_payload_rejects_non_json() -> None:
    with pytest.raises(ValueError, match="模型返回的JSON结构无效"):
        parse_model_payload("这不是JSON")


def test_render_text_rebuilds_citations_from_structured_ranks() -> None:
    text = "员工可以享受5天年假[证据99]。"

    rendered_text = render_text_with_citations(
        text=text,
        citation_ranks=[1],
    )

    assert rendered_text == "员工可以享受5天年假。[来源 1]"


def test_render_text_removes_grouped_model_citations() -> None:
    text = "仅涉及餐费（证据1、证据2）及调休（证据3）。"

    rendered_text = render_text_with_citations(
        text=text,
        citation_ranks=[1, 2, 3],
    )

    assert rendered_text == (
        "仅涉及餐费及调休。"
        "[来源 1][来源 2][来源 3]"
    )


def test_render_text_replaces_unbracketed_internal_evidence_ranks() -> None:
    text = "证据1、2、3分别说明交通情形，证据7规定补助标准。"

    rendered_text = render_text_with_citations(
        text=text,
        citation_ranks=[1, 2, 3, 7],
    )

    assert rendered_text == (
        "相关制度来源分别说明交通情形，相关制度来源规定补助标准。"
        "[来源 1][来源 2][来源 3][来源 7]"
    )


def test_parse_model_payload_reports_validation_reason() -> None:
    raw_answer = (
        '{"status":"answered",'
        '"answer":"P3月薪为15000元至20000元。",'
        '"detail":"额外说明",'
        '"citation_ranks":[1]}'
    )

    with pytest.raises(
        ValueError,
        match="answered的detail必须为空",
    ):
        parse_model_payload(raw_answer)
