from app.splitters.token_counter import count_tokens


def test_fake_tokenizer() -> None:
    class FakeTokenizer:
        def encode(
            self,
            text: str,
            add_special_tokens: bool,
        ) -> list[int]:
            assert text == "测试文本"
            assert add_special_tokens is False
            return [101, 102, 103]

    fake_tokenizer = FakeTokenizer()
    assert count_tokens("测试文本",fake_tokenizer) == 3
