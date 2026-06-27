"""LLM 消息、响应与工具调用数据模型。"""
from typing import Any, Literal

from pydantic import BaseModel, field_validator


class Message(BaseModel):
    """聊天消息。"""
    role: Literal["system", "user", "assistant", "tool"]
    content: str

    @field_validator("content")
    @classmethod
    def _nonempty(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("content 不能为空")
        return v


class TokenUsage(BaseModel):
    """token 用量。"""
    prompt_tokens: int
    completion_tokens: int

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


class ToolCall(BaseModel):
    """工具调用请求(LLM 期望调用某工具)。"""
    name: str
    arguments: dict[str, Any] = {}


class LLMResponse(BaseModel):
    """LLM 完成响应。"""
    content: str
    model: str
    usage: TokenUsage
    tool_calls: list[ToolCall] = []
    raw: dict[str, Any] = {}      # 原始 provider 响应,供调试
