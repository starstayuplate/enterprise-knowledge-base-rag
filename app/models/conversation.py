from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class ConversationMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1)
    model_config = ConfigDict(frozen=True)


class QueryRewritePayload(BaseModel):
    standalone_question: str = Field(min_length=1)
    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )
