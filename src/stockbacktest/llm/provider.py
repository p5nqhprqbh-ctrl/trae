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


from abc import ABC, abstractmethod


class LLMProvider(ABC):
    """LLM provider 统一接口。屏蔽 OpenAI/Anthropic/Ollama 差异。

    所有 agent 通过此接口调用 LLM,便于切换 provider 与测试 mock。
    """

    @abstractmethod
    def complete(
        self,
        messages: list[Message],
        model: str,
        temperature: float = 0.2,
        response_format: type[BaseModel] | None = None,
        tools: list[ToolCall] | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        """调用 LLM,返回响应。

        Args:
            messages: 聊天消息列表。
            model: 模型名(如 "gpt-4o-mini")。
            temperature: 采样温度,默认 0.2(平衡确定性与创造性)。
            response_format: 若提供,期望结构化输出(Pydantic 模型)。
            tools: 可用工具列表(本期不强制实现)。
            max_tokens: 最大输出 token 数。

        Returns:
            LLMResponse: 含 content 与 token 用量。
        """
