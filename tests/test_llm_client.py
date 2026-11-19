import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from httpx import Request
from openai import APIError

from app.config import LLMSettings
from app.llm_client import LLMClient


def test_answer_returns_model_content() -> None:
    settings = LLMSettings("test-key", "https://example.com", "test-model")
    client = LLMClient(settings)
    completion = SimpleNamespace(
        choices=[SimpleNamespace(
            message=SimpleNamespace(content="第二个假答案")
        )]
    )
    client._client.chat.completions.create = AsyncMock(
        return_value=completion
    )
    answer = asyncio.run(client.answer("测试问题"))
    assert answer == "第二个假答案"


def test_answer_rejects_empty_content() -> None:
    settings = LLMSettings("test-key", "https://example.com", "test-model")
    client = LLMClient(settings)
    completion = SimpleNamespace(
        choices=[SimpleNamespace(
            message=SimpleNamespace(content="")
        )]
    )
    client._client.chat.completions.create = AsyncMock(
        return_value=completion
    )

    with pytest.raises(RuntimeError, match="模型返回了空答案"):
        asyncio.run(client.answer("测试问题"))


def test_answer_converts_sdk_error() -> None:
    settings = LLMSettings("test-key", "https://example.com", "test-model")
    client = LLMClient(settings)
    sdk_error = APIError(
        "测试用 SDK 故障",
        request=Request("POST", "https://example.com"),
        body=None,
    )
    client._client.chat.completions.create = AsyncMock(
        side_effect=sdk_error
    )

    with pytest.raises(RuntimeError, match="模型服务调用失败") as error:
        asyncio.run(client.answer("测试问题"))

    assert error.value.__cause__ is sdk_error


def test_generate_sends_messages_to_sdk() -> None:
    settings = LLMSettings(
        "test-key",
        "https://example.com",
        "test-model",
    )
    client = LLMClient(settings)

    completion = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content="证据支持的假答案")
            )
        ]
    )
    client._client.chat.completions.create = AsyncMock(
        return_value=completion
    )

    messages = [
        {"role": "system", "content": "只能依据证据回答"},
        {"role": "user", "content": "证据和问题"},
    ]

    answer = asyncio.run(client.generate(messages))

    assert answer == "证据支持的假答案"
    client._client.chat.completions.create.assert_awaited_once_with(
        model="test-model",
        messages=messages,
    )