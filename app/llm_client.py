from openai import APIError, AsyncOpenAI

from app.config import LLMSettings


class LLMClient:
    def __init__(self, settings: LLMSettings) -> None:
        self._model = settings.model
        self._client = AsyncOpenAI(
            api_key=settings.api_key,
            base_url=settings.base_url,
        )

    async def answer(self, question: str) -> str:
        messages = [
            {
                "role": "user",
                "content": question,
            }
        ]
        return await self.generate(messages)

    async def generate(
        self,
        messages: list[dict[str, str]],
    ) -> str:
        try:
            completion = await self._client.chat.completions.create(
                model=self._model,
                messages=messages,
            )
        except APIError as error:
            raise RuntimeError("模型服务调用失败") from error

        content = completion.choices[0].message.content
        if not content:
            raise RuntimeError("模型返回了空答案")
        return content
