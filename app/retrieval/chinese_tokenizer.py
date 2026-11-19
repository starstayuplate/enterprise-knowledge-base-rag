import jieba


DOMAIN_TERMS = (
    "年假",
    "病假",
    "调休",
    "差旅",
    "加班餐费",
    "公共Wi-Fi",
)

_tokenizer = jieba.Tokenizer()

for term in DOMAIN_TERMS:
    _tokenizer.add_word(term.lower())


def tokenize_chinese(text: str) -> list[str]:
    cleaned = text.strip().lower()

    if not cleaned:
        return []

    tokens = _tokenizer.lcut(
        cleaned,
        cut_all=False,
    )

    return [
        token.strip()
        for token in tokens
        if token.strip()
        and any(char.isalnum() for char in token)
    ]