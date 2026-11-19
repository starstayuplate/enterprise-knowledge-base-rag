import json
import logging

from pydantic import ValidationError

from app.llm_client import LLMClient
from app.models.conversation import ConversationMessage, QueryRewritePayload

logger = logging.getLogger(__name__)


REWRITE_SYSTEM_PROMPT = """
1. 只改写问题，不回答问题。
2. 历史仅用于理解指代，不是事实证据。
3. 不得添加历史和当前问题都没有的事实。
4. 问题已经独立时保持原意。
5. 只输出包含 standalone_question 的 JSON。
6. 只使用最近一条已经消歧的历史用户问题确定主题，
   不复制旧助手回答里的数字、金额、日期或结论。
7. 尽量保留原对话中的制度业务名词，不随意换成新术语。
8. 只补全当前追问，不重复已经回答过的旧问题，保持一个检索意图。
""".strip()
REWRITE_USER_TEMPLATE = """
<conversation_history>
{history_json}
</conversation_history>
<current_question>
{question}
</current_question>
""".strip()


def build_rewrite_messages(
    question: str,
    history: list[ConversationMessage],
) -> list[dict[str, str]]:
    user_history = [
        message.model_dump()
        for message in history
        if message.role == "user"
    ]
    history_data = user_history[-1:]
    history_json = json.dumps(history_data, ensure_ascii=False)
    user_content = REWRITE_USER_TEMPLATE.format(
        history_json=history_json,
        question=question,
    )
    return [
        {"role": "system", "content": REWRITE_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


class QueryRewriteError(RuntimeError):
    """模型返回的问题改写结果无效。"""


class QueryRewriter:
    def __init__(
        self,
        client: LLMClient,
    ) -> None:
        self._client = client

    async def rewrite(
        self,
        question: str,
        history: list[ConversationMessage],
    ) -> str:
        if not history:
            return question
        messages = build_rewrite_messages(
            question=question,
            history=history,
        )
        raw_response = await self._client.generate(
            messages=messages,
        )
        try:
            payload = QueryRewritePayload.model_validate_json(
                raw_response
            )
            standalone_question = payload.standalone_question
            logger.info(
                "event=query_rewrite_completed "
                "history_message_count=%d "
                "original_question_length=%d "
                "standalone_question_length=%d "
                "changed=%s",
                len(history),
                len(question),
                len(standalone_question),
                question != standalone_question,
            )
        except ValidationError as error:
            raise QueryRewriteError(
                "问题改写结果无效"
            ) from error

        return standalone_question
