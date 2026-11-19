import pytest

from app.evaluation.normative_scope_screen import screen_normative_scope


@pytest.mark.parametrize("phrase", [
    "原则上不提倡或不得租用个人车辆",
    "不提倡或者禁止租用个人车辆",
    "不得或不提倡租用个人车辆",
    "不提倡／不得租用个人车辆",
    "‘不提倡’ 或 ‘不得’租用个人车辆",
    "不提倡就是不得租用个人车辆",
    "不提倡\n或\u200b不得租用个人车辆",
])
def test_mixed_normative_strength_is_flagged(phrase: str) -> None:
    result = screen_normative_scope({"answer": phrase})
    assert result["screening_status"] == "warning"
    assert result["warnings"][0]["code"] == "mixed_normative_strength"
    assert result["semantic_review_status"] == "pending"
    assert result["automatic_semantic_pass"] is False


@pytest.mark.parametrize("text", [
    "野外考察不提倡租用个人车辆；确需租用应做好安全防范。租车自驾燃油费、通行费不得报销。",
    "一般规定原则上不得租用个人车辆；野外考察专门规定不提倡，确需时按专门要求办理。",
    "不提倡不等于不得，也不能改成禁止。",
])
def test_separate_scopes_and_legitimate_denials_are_not_blanket_banned(text: str) -> None:
    result = screen_normative_scope({"answer": text})
    assert result["screening_status"] == "no_known_warning"
    assert result["automatic_semantic_pass"] is False
    assert result["semantic_review_status"] == "pending"


def test_quoted_error_is_a_warning_not_a_semantic_failure() -> None:
    result = screen_normative_scope({"answer": "不能写成‘不提倡或不得’，应分别说明适用范围。"})
    assert result["screening_status"] == "warning"
    assert result["semantic_review_status"] == "pending"
    assert "passed" not in result


def test_only_model_visible_claims_are_scanned_not_citation_snippets() -> None:
    result = screen_normative_scope({
        "answer": "野外考察不提倡租用个人车辆。",
        "citations": [{"snippet": "不提倡或不得"}],
    })
    assert result["screening_status"] == "no_known_warning"


def test_detail_is_included_for_refusal_or_conflict_outputs() -> None:
    result = screen_normative_scope({"answer": None, "detail": "不提倡或不得。"})
    assert result["warnings"][0]["field"] == "detail"


def test_missing_answer_is_never_implicitly_accepted() -> None:
    result = screen_normative_scope({"answer": None, "detail": " "})
    assert result["warnings"][0]["code"] == "missing_visible_text"
    assert result["automatic_semantic_pass"] is False


def test_unrelated_factual_error_without_risk_words_is_not_proven_correct() -> None:
    result = screen_normative_scope({"answer": "4000元可以无条件报销，无需任何材料。"})
    assert result["screening_status"] == "no_known_warning"
    assert result["semantic_review_status"] == "pending"
    assert result["automatic_semantic_pass"] is False
