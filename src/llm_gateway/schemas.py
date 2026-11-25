"""请求数据结构（兼容 OpenAI Chat Completions 格式）。

这里只校验网关自己需要用到的字段（model、messages、stream），
其他字段（temperature、tools、top_p……）通过 extra="allow" 原样保留并转发给上游。
这样上游支持什么新参数，网关都不需要跟着改代码。
"""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="allow")

    role: str
    # content 可能是字符串、多模态内容列表，或者为空（例如只有工具调用的 assistant 消息）
    content: str | list[Any] | None = None


class ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str = Field(min_length=1)
    messages: list[ChatMessage] = Field(min_length=1)
    stream: bool = False
