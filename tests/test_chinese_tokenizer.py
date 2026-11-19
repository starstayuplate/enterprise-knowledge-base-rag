from app.retrieval.chinese_tokenizer import (
    tokenize_chinese,
)


def test_preserves_domain_term() -> None:
    tokens = tokenize_chinese("员工可以申请年假。")

    assert "年假" in tokens


def test_normalizes_and_removes_punctuation() -> None:
    tokens = tokenize_chinese("公共Wi-Fi！")

    assert tokens == ["公共wi-fi"]


def test_blank_text_returns_empty_list() -> None:
    assert tokenize_chinese("   ") == []


def test_query_and_document_share_domain_term() -> None:
    query_tokens = tokenize_chinese("年假有几天")
    document_tokens = tokenize_chinese(
        "员工每年享受5天年假"
    )

    assert (
        set(query_tokens) & set(document_tokens)
        == {"年假"}
    )