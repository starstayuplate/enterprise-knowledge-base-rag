import asyncio

import pytest

from app.models.conversation import ConversationMessage
from app.services.query_rewriter import QueryRewriteError, QueryRewriter


class FakeLLMClient:
    def __init__(self, response: str) -> None:
        self.call_count = 0
        self.received_messages: list[dict[str, str]] | None = None
        self.response = response

    async def generate(self, messages: list[dict[str, str]]) -> str:
        self.call_count += 1
        self.received_messages = messages
        return self.response


def test_rewriter_returns_original_question_without_history() -> None:
    fake_client = FakeLLMClient(
        response='{"standalone_question":"这段响应不应被使用"}'
    )
    rewriter = QueryRewriter(fake_client)
    result = asyncio.run(rewriter.rewrite(
            question="远程办公需要提前多久申请？",
            history=[],
        )
    )
    assert result == "远程办公需要提前多久申请？"
    assert fake_client.call_count == 0


def test_rewriter_uses_history_to_build_standalone_question() -> None:
    user_content = "员工每年可以享受多少天年假？"
    assistant_content = "员工每年可以享受5天年假。"
    question = "那需要谁批准？"

    fake_client = FakeLLMClient('{"standalone_question":"年假申请需要谁批准？"}')
    rewriter = QueryRewriter(fake_client)
    history = [
        ConversationMessage(role="user", content=user_content),
        ConversationMessage(role="assistant", content=assistant_content),
    ]
    result = asyncio.run(rewriter.rewrite(
            question=question,
            history=history,
        )
    )
    messages = fake_client.received_messages
    assert messages is not None
    assert len(messages) == 2
    assert messages[0]["role"] == "system"
    assert messages[1]["role"] == "user"

    user_prompt = messages[1]["content"]
    assert user_content in user_prompt
    assert assistant_content not in user_prompt
    assert question in user_prompt

    assert result == "年假申请需要谁批准？"
    assert fake_client.call_count == 1


def test_rewriter_only_uses_latest_resolved_user_question() -> None:
    older_question = "年假有几天？"
    latest_question = "晚餐报销需要什么材料？"
    current_question = "那需要向谁申请？"
    fake_client = FakeLLMClient(
        '{"standalone_question":"晚餐报销需要向谁申请？"}'
    )
    rewriter = QueryRewriter(fake_client)
    history = [
        ConversationMessage(role="user", content=older_question),
        ConversationMessage(role="assistant", content="5天"),
        ConversationMessage(role="user", content=latest_question),
        ConversationMessage(role="assistant", content="需要审批记录"),
    ]

    result = asyncio.run(
        rewriter.rewrite(
            question=current_question,
            history=history,
        )
    )

    messages = fake_client.received_messages
    assert messages is not None
    user_prompt = messages[1]["content"]
    assert latest_question in user_prompt
    assert older_question not in user_prompt
    assert result == "晚餐报销需要向谁申请？"


def test_rewriter_rejects_non_json_output() -> None:
    fake_client = FakeLLMClient("这不是JSON")
    rewriter = QueryRewriter(fake_client)
    user_content = "员工每年可以享受多少天年假？"
    assistant_content = "员工每年可以享受5天年假。"
    question = "那需要谁批准？"
    history = [
        ConversationMessage(role="user", content=user_content),
        ConversationMessage(role="assistant", content=assistant_content),
    ]
    with pytest.raises(
        QueryRewriteError,
        match="问题改写结果无效",
    ):
        asyncio.run(
            rewriter.rewrite(
                question=question,
                history=history,
            )
        )


def test_rewriter_rejects_extra_output_fields() -> None:
    fake_client = FakeLLMClient(
        '{"standalone_question": "年假申请需要谁批准？",'
        '"answer": "直属负责人"}'
    )
    rewriter = QueryRewriter(fake_client)
    user_content = "员工每年可以享受多少天年假？"
    assistant_content = "员工每年可以享受5天年假。"
    question = "那需要谁批准？"
    history = [
        ConversationMessage(role="user", content=user_content),
        ConversationMessage(role="assistant", content=assistant_content),
    ]
    with pytest.raises(QueryRewriteError, match="问题改写结果无效"):
        asyncio.run(
            rewriter.rewrite(
                question=question,
                history=history,
            )
        )


def test_rewriter_logs_metadata_without_sensitive_text(
    caplog: pytest.LogCaptureFixture,
) -> None:
    history_question = "员工每年可以享受多少天年假？"
    history_answer = "员工每年可以享受5天年假。"
    current_question = "那需要谁批准？"
    standalone_question = "年假申请需要谁批准？"

    fake_client = FakeLLMClient(
        response=(
            '{"standalone_question":'
            '"年假申请需要谁批准？"}'
        )
    )
    rewriter = QueryRewriter(fake_client)
    history = [
        ConversationMessage(
            role="user",
            content=history_question,
        ),
        ConversationMessage(
            role="assistant",
            content=history_answer,
        ),
    ]

    caplog.set_level(
        "INFO",
        logger="app.services.query_rewriter",
    )

    asyncio.run(
        rewriter.rewrite(
            question=current_question,
            history=history,
        )
    )

    assert "event=query_rewrite_completed" in caplog.text
    assert "history_message_count=2" in caplog.text
    assert "changed=True" in caplog.text

    assert history_question not in caplog.text
    assert history_answer not in caplog.text
    assert current_question not in caplog.text
    assert standalone_question not in caplog.text


def test_rewriter_rejects_whitespace_only_question() -> None:
    fake_client = FakeLLMClient(
        '{"standalone_question":"   "}'
    )
    rewriter = QueryRewriter(fake_client)
    user_content = "员工每年可以享受多少天年假？"
    assistant_content = "员工每年可以享受5天年假。"
    question = "那需要谁批准？"
    history = [
        ConversationMessage(role="user", content=user_content),
        ConversationMessage(role="assistant", content=assistant_content),
    ]
    with pytest.raises(
        QueryRewriteError,
        match="问题改写结果无效",
    ):
        asyncio.run(
            rewriter.rewrite(
                question=question,
                history=history,
            )
        )
