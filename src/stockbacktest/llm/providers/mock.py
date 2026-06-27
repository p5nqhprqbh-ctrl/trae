"""MockLLMProvider:按预设脚本返回响应,供测试。CI 中绝不调真实 LLM。"""
from dataclasses import dataclass, field
from typing import Any

from stockbacktest.llm.provider import (
    LLMProvider, LLMResponse, Message, TokenUsage, ToolCall,
)


@dataclass
class _MockCall:
    """记录一次 mock 调用,供断言。"""
    messages: list[Message]
    model: str
    temperature: float
    response_format: Any
    tools: Any
    max_tokens: int | None


class MockLLMProvider(LLMProvider):
    """按预设脚本返回响应的 mock provider。

    用法:
        m = MockLLMProvider(responses=[resp1, resp2])
        # 前两次 complete 返回 resp1, resp2
        # 第三次若无响应,返回空默认(或抛 RuntimeError,取决于 strict)
    """

    def __init__(self, responses: list[LLMResponse] | None = None,
                 strict: bool = False):
        # responses=None:无预设,返回默认响应;responses=[]:显式空脚本,调用时抛错
        self._responses = list(responses) if responses is not None else None
        self._strict = strict
        self.calls: list[_MockCall] = []

    def complete(
        self,
        messages: list[Message],
        model: str,
        temperature: float = 0.2,
        response_format: type | None = None,
        tools: list[ToolCall] | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        self.calls.append(_MockCall(
            messages=list(messages), model=model, temperature=temperature,
            response_format=response_format, tools=tools, max_tokens=max_tokens,
        ))
        if self._responses:
            return self._responses.pop(0)
        # 脚本耗尽或显式空列表:strict 或已提供脚本则抛错
        if self._strict or self._responses is not None:
            raise RuntimeError("No more mock responses")
        return LLMResponse(
            content="", model="mock",
            usage=TokenUsage(prompt_tokens=0, completion_tokens=0),
        )
