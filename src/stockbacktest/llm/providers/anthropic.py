"""Anthropic provider(可选依赖)。"""
import time
from typing import Any

from stockbacktest.llm.provider import (
    LLMProvider, LLMResponse, Message, TokenUsage, ToolCall,
)


class AnthropicProvider(LLMProvider):
    """基于 anthropic SDK 的 provider。system 消息单独传。"""

    def __init__(self, api_key: str, max_retries: int = 3,
                 retry_delay: float = 0.1):
        self._api_key = api_key
        self._max_retries = max_retries
        self._retry_delay = retry_delay
        self._client = self._build_client()

    def _build_client(self):
        try:
            from anthropic import Anthropic
        except ImportError:
            return None
        return Anthropic(api_key=self._api_key)

    def complete(
        self,
        messages: list[Message],
        model: str,
        temperature: float = 0.2,
        response_format: type | None = None,
        tools: list[ToolCall] | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        if self._client is None:
            self._client = self._build_client()
            if self._client is None:
                raise ImportError(
                    "anthropic 未安装。请运行: pip install stockbacktest[llm-anthropic]"
                )

        # 分离 system 与对话消息
        system_msgs = [m for m in messages if m.role == "system"]
        convo = [m for m in messages if m.role != "system"]
        system_text = "\n".join(m.content for m in system_msgs) if system_msgs else None

        msg_dicts = [{"role": m.role, "content": m.content} for m in convo]
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": msg_dicts,
            "temperature": temperature,
            "max_tokens": max_tokens or 1024,
        }
        if system_text:
            kwargs["system"] = system_text

        last_err: Exception | None = None
        for attempt in range(self._max_retries):
            try:
                raw = self._client.messages.create(**kwargs)
                return self._parse(raw)
            except Exception as e:
                last_err = e
                if attempt < self._max_retries - 1:
                    time.sleep(self._retry_delay * (2 ** attempt))
        raise last_err  # type: ignore[misc]

    def _parse(self, raw) -> LLMResponse:
        # anthropic: content 是 list of content block
        content_blocks = getattr(raw, "content", [])
        text = ""
        for block in content_blocks:
            if hasattr(block, "text"):
                text += block.text
        usage = raw.usage
        return LLMResponse(
            content=text,
            model=getattr(raw, "model", "anthropic"),
            usage=TokenUsage(
                prompt_tokens=getattr(usage, "input_tokens", 0) or 0,
                completion_tokens=getattr(usage, "output_tokens", 0) or 0,
            ),
            raw={"id": getattr(raw, "id", "")},
        )
